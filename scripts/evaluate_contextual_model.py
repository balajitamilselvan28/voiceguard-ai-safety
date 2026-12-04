"""Evaluate the bundled contextual model on the fixed held-out test split."""

from __future__ import annotations

from sklearn.metrics import classification_report, confusion_matrix

from voiceguard.contextual.service import ContextualSafetyDetector
from voiceguard.contextual.training import load_corpus, model_input

if __name__ == "__main__":
    detector = ContextualSafetyDetector()
    test_examples = tuple(
        example for example in load_corpus() if example["split"] == "test"
    )
    expected = [example["label"] for example in test_examples]
    predicted = detector.model.predict([model_input(example) for example in test_examples])
    labels = sorted(set(expected))
    print(
        classification_report(
            expected,
            predicted,
            labels=labels,
            zero_division=0,
            digits=3,
        )
    )
    print("labels:", labels)
    print("confusion_matrix:")
    for row in confusion_matrix(expected, predicted, labels=labels):
        print(tuple(int(value) for value in row))
