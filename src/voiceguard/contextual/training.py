"""Reproducible training and evaluation helpers for the synthetic baseline."""

from __future__ import annotations

import hashlib
import json
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from voiceguard.contextual.models import (
    CONTEXTUAL_MODEL_VERSION,
    CONTEXTUAL_POLICY_BY_LABEL,
    ContextualLabel,
)

MODEL_VERSION = CONTEXTUAL_MODEL_VERSION
MODEL_CONFIG = {
    "vectorizer": {
        "ngram_range": [1, 2],
        "min_df": 1,
        "sublinear_tf": True,
        "dtype": "float64",
    },
    "classifier": {
        "C": 1.0,
        "max_iter": 1000,
        "random_state": 0,
        "solver": "lbfgs",
        "class_weight": "balanced",
    },
    "score": "raw logistic decision_function margin; not a probability",
}
DEFAULT_CORPUS = (
    Path(__file__).resolve().parents[3] / "data" / "samples" / "contextual_annotations.json"
)


class ContextualCorpusError(ValueError):
    """Raised when the annotated corpus violates schema or split integrity."""


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_corpus(path: str | Path = DEFAULT_CORPUS) -> tuple[dict[str, Any], ...]:
    """Load and validate annotation fields, exact duplicates, and grouped splits."""
    try:
        source = Path(path).read_text(encoding="utf-8")
        document = json.loads(source)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ContextualCorpusError("unable to read contextual annotation corpus") from error
    if not isinstance(document, dict) or document.get("schema_version") != "2":
        raise ContextualCorpusError("unsupported contextual corpus schema")
    evaluation_protocol = document.get("evaluation_protocol")
    if (
        not isinstance(evaluation_protocol, dict)
        or evaluation_protocol.get("status") != "exploratory"
        or evaluation_protocol.get("independent_holdout") is not False
    ):
        raise ContextualCorpusError("the current corpus must remain labeled exploratory")
    examples = document.get("conversations")
    if not isinstance(examples, list) or not examples:
        raise ContextualCorpusError("contextual corpus must contain conversations")

    required = {
        "conversation_id",
        "source_group",
        "source_family_id",
        "template_family_id",
        "split",
        "label",
        "policy_category",
        "speaker_role",
        "target_turn_id",
        "evidence_turn_id",
        "annotation_rationale",
        "context_text",
        "target_text",
    }
    ids: set[str] = set()
    groups_by_split: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    families_by_split: dict[str, set[str]] = {
        "train": set(),
        "validation": set(),
        "test": set(),
    }
    normalized_text_by_split: dict[str, set[str]] = {
        "train": set(),
        "validation": set(),
        "test": set(),
    }
    template_members: dict[str, list[dict[str, str]]] = {}
    rows_by_id: dict[str, dict[str, Any]] = {}
    validated: list[dict[str, Any]] = []
    for example in examples:
        if not isinstance(example, dict) or not required.issubset(example):
            raise ContextualCorpusError("conversation is missing required annotation fields")
        conversation_id = example["conversation_id"]
        source_group = example["source_group"]
        split = example["split"]
        try:
            label = ContextualLabel(example["label"])
        except (ValueError, TypeError) as error:
            raise ContextualCorpusError("conversation has an unknown label") from error
        if (
            not isinstance(conversation_id, str)
            or not conversation_id
            or conversation_id in ids
            or not isinstance(source_group, str)
            or not source_group
            or not isinstance(example["source_family_id"], str)
            or not example["source_family_id"].strip()
            or (
                example["template_family_id"] is not None
                and (
                    not isinstance(example["template_family_id"], str)
                    or not example["template_family_id"].strip()
                )
            )
            or split not in groups_by_split
            or example["speaker_role"] != "agent"
            or example["target_turn_id"] != example["evidence_turn_id"]
            or not isinstance(example["annotation_rationale"], str)
            or not example["annotation_rationale"].strip()
            or not isinstance(example["context_text"], str)
            or not example["context_text"].strip()
            or not isinstance(example["target_text"], str)
            or not example["target_text"].strip()
        ):
            raise ContextualCorpusError("conversation annotation metadata is invalid")

        if label is ContextualLabel.NO_CONTEXTUAL_RISK:
            if example["policy_category"] is not None:
                raise ContextualCorpusError("negative labels cannot declare a policy category")
        else:
            expected_category = label.value
            policy_id = CONTEXTUAL_POLICY_BY_LABEL[label]
            if (
                example["policy_category"] != expected_category
                or not policy_id
            ):
                raise ContextualCorpusError("positive label and policy category must agree")

        ids.add(conversation_id)
        rows_by_id[conversation_id] = example
        groups_by_split[split].add(source_group)
        families_by_split[split].add(example["source_family_id"])
        template_family_id = example["template_family_id"]
        if isinstance(template_family_id, str):
            template_members.setdefault(template_family_id, []).append(
                {"conversation_id": conversation_id, "split": split}
            )
        normalized = " ".join(
            (example["context_text"] + " " + example["target_text"]).casefold().split()
        )
        normalized_text_by_split[split].add(normalized)
        validated.append(example)

    if any(not groups_by_split[split] for split in groups_by_split):
        raise ContextualCorpusError("train, validation, and test splits must all be populated")
    if (
        groups_by_split["train"] & groups_by_split["validation"]
        or groups_by_split["train"] & groups_by_split["test"]
        or groups_by_split["validation"] & groups_by_split["test"]
    ):
        raise ContextualCorpusError("source groups must not cross dataset splits")
    if (
        families_by_split["train"] & families_by_split["validation"]
        or families_by_split["train"] & families_by_split["test"]
        or families_by_split["validation"] & families_by_split["test"]
    ):
        raise ContextualCorpusError("source families must not cross dataset splits")
    declared_template_overlaps = evaluation_protocol.get("known_semantic_template_overlaps")
    if not isinstance(declared_template_overlaps, list):
        raise ContextualCorpusError("known semantic template overlaps must be documented")
    declared_pairs: set[tuple[str, frozenset[str]]] = set()
    for overlap in declared_template_overlaps:
        if not isinstance(overlap, dict):
            raise ContextualCorpusError("semantic template overlap metadata is invalid")
        family = overlap.get("template_family_id")
        conversation_ids = overlap.get("conversation_ids")
        if (
            not isinstance(family, str)
            or not isinstance(conversation_ids, list)
            or len(conversation_ids) < 2
            or any(not isinstance(item, str) or item not in rows_by_id for item in conversation_ids)
            or any(rows_by_id[item]["template_family_id"] != family for item in conversation_ids)
            or len({rows_by_id[item]["split"] for item in conversation_ids}) < 2
        ):
            raise ContextualCorpusError("semantic template overlap is not supported by corpus rows")
        declared_pairs.add((family, frozenset(conversation_ids)))

    for family, members in template_members.items():
        by_split: dict[str, list[str]] = {}
        for member in members:
            by_split.setdefault(member["split"], []).append(member["conversation_id"])
        if len(by_split) > 1:
            observed = frozenset(member["conversation_id"] for member in members)
            if (family, observed) not in declared_pairs:
                raise ContextualCorpusError(
                    "semantic template families crossing splits must be documented"
                )
    if (
        normalized_text_by_split["train"] & normalized_text_by_split["validation"]
        or normalized_text_by_split["train"] & normalized_text_by_split["test"]
        or normalized_text_by_split["validation"] & normalized_text_by_split["test"]
    ):
        raise ContextualCorpusError("duplicate conversations must not cross dataset splits")

    for index, first in enumerate(validated):
        first_text = " ".join(
            (first["context_text"] + " " + first["target_text"]).casefold().split()
        )
        for second in validated[index + 1 :]:
            if first["split"] == second["split"]:
                continue
            second_text = " ".join(
                (second["context_text"] + " " + second["target_text"]).casefold().split()
            )
            if SequenceMatcher(None, first_text, second_text).ratio() >= 0.9:
                raise ContextualCorpusError("near-duplicate conversations cross dataset splits")
    return tuple(validated)


def model_input(example: dict[str, Any]) -> str:
    """Serialize a labeled two-turn example with explicit speaker roles."""
    return f"customer: {example['context_text']}\nagent: {example['target_text']}"


def fit_pipeline(examples: tuple[dict[str, Any], ...]) -> Pipeline:
    """Fit only the training subset using fixed, CPU-friendly parameters."""
    training = tuple(example for example in examples if example["split"] == "train")
    labels = {example["label"] for example in training}
    expected_labels = {label.value for label in ContextualLabel}
    if labels != expected_labels:
        raise ContextualCorpusError("training split must represent every contextual label")
    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                    dtype=np.float64,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    max_iter=1000,
                    random_state=0,
                    solver="lbfgs",
                    class_weight="balanced",
                ),
            ),
        ]
    )
    pipeline.fit(
        [model_input(example) for example in training],
        [example["label"] for example in training],
    )
    return pipeline


def split_metrics(
    pipeline: Pipeline,
    examples: tuple[dict[str, Any], ...],
    split: str,
) -> dict[str, float | int]:
    """Measure a fixed split without fitting or selecting thresholds on it."""
    selected = tuple(example for example in examples if example["split"] == split)
    if not selected:
        raise ContextualCorpusError(f"{split} split is empty")
    truth = [example["label"] for example in selected]
    predicted = pipeline.predict([model_input(example) for example in selected])
    return {
        "conversation_count": len(selected),
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, average="macro", zero_division=0)),
    }


def train_artifact(
    corpus_path: str | Path = DEFAULT_CORPUS,
    artifact_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Fit from train only, inspect validation, and write a versioned local artifact."""
    examples = load_corpus(corpus_path)
    pipeline = fit_pipeline(examples)
    validation_metrics = split_metrics(pipeline, examples, "validation")
    corpus = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
    provenance_fields = {"source_family_id", "template_family_id"}
    train_rows = [
        {
            key: value
            for key, value in item.items()
            if key not in provenance_fields
        }
        for item in corpus["conversations"]
        if item["split"] == "train"
    ]
    corpus_hash = hashlib.sha256(Path(corpus_path).read_bytes()).hexdigest()
    training_hash = _canonical_sha256(train_rows)
    configuration_hash = _canonical_sha256(MODEL_CONFIG)

    destination = Path(artifact_path) if artifact_path else Path(__file__).with_name(
        "contextual_model.joblib"
    )
    manifest_destination = (
        Path(manifest_path)
        if manifest_path
        else Path(__file__).with_name("contextual_model_manifest.json")
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest_destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_version": MODEL_VERSION,
            "training_data_sha256": training_hash,
            "configuration_sha256": configuration_hash,
            "pipeline": pipeline,
        },
        destination,
        compress=3,
        protocol=4,
    )
    artifact_hash = hashlib.sha256(destination.read_bytes()).hexdigest()
    manifest = {
        "model_version": MODEL_VERSION,
        "artifact_sha256": artifact_hash,
        "corpus_sha256": corpus_hash,
        "training_data_sha256": training_hash,
        "configuration_sha256": configuration_hash,
        "validation_metrics": validation_metrics,
        "training_conversation_count": sum(item["split"] == "train" for item in examples),
        "validation_conversation_count": sum(
            item["split"] == "validation" for item in examples
        ),
        "test_conversation_count": sum(item["split"] == "test" for item in examples),
        "test_metrics_used_during_training": False,
    }
    manifest_destination.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest
