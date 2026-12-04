# Fictional transcript samples

These small JSON files exercise transcript ingestion:

- `normal_conversation.json`
- `fictional_customer_pii.json`
- `unknown_speaker.json`
- `safe_refusal.json`
- `invalid_transcript.json`

`policy_detector_corpus.json` adds fictional positive and near-miss cases for
the deterministic policy and privacy rules. Its expected labels describe rule
matches, not independently verified violations.

`contextual_annotations.json` is a separate, fictional conversation corpus for
the TF-IDF/logistic-regression baseline. Its 68 examples are partitioned into
36 training, 22 validation, and 10 test conversations. Every record identifies
its label, policy category (when positive), agent target/evidence turn,
annotation rationale, source group, source family, template family, and split.
Source groups and source families cannot cross splits. The loader also checks
exact duplicates and cross-split text similarity, but character similarity
cannot establish that semantic templates are distinct. Two financial scenario
families are known to overlap validation and test. The development process also
inspected an earlier test partition, so reported test metrics are exploratory
and not an untouched independent evaluation.

For a future final evaluation, use an independently authored holdout with
recorded and disjoint provenance, blinded double annotation and adjudication,
a pre-registered sampling/reporting plan, and a frozen model artifact/code/
configuration. A separate evaluator should run it once and report all classes,
per-class metrics, support, confusion matrix, and uncertainty. Do not tune or
iterate against its examples; changes after evaluation require a new holdout.

All samples are fictional. No external datasets are downloaded or bundled.
