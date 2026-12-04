# VoiceGuard

VoiceGuard is an **AI Voice Agent Safety & Invariant Verification Framework** selected for the Yubi Engineering Campus Challenge, **Problem 4**.

## Problem

Autonomous voice agents operating at scale can produce policy violations, unsafe responses, or privacy leaks. VoiceGuard is intended to validate and audit conversation transcripts with explicit evidence and human review for uncertain findings. It is not a claim that all safety violations can be detected or prevented.

## Current implementation status

This repository currently provides the Python package foundation, a FastAPI application, health/version endpoints, configuration validation, structured PII-conscious logging, Docker targets, transcript ingestion, and SQLite submission/audit lifecycle storage.

The transcript domain models, normalization and validation endpoint, idempotent submission API, lease-aware processing pipeline, append-only audit metadata and event storage, sensitive-payload retention operation, deterministic policy/privacy detectors, a small contextual TF-IDF/logistic-regression baseline, structural evidence verification, conversation-level assessment, and repository-backed human-review workflow are implemented. `POST /v1/process` connects these components and atomically persists the assessment, audit lifecycle completion, and an eligible review task. Contextual predictions remain unverified candidates; the system does not semantically confirm violations or produce calibrated probabilities. The review workflow has no reviewer endpoints or authentication integration.

## Technology

- Python 3.12
- FastAPI, Pydantic, Uvicorn, scikit-learn
- SQLite with WAL, versioned schema migrations, bounded write contention handling, and append-only audit/event tables
- uv with the resolved `uv.lock`
- pytest, HTTPX, Ruff
- Docker runtime and test targets

No datasets, model weights, or external services are downloaded during startup.

## Repository structure

```text
src/voiceguard/
  main.py, config.py
  api/                 Health, transcript validation, submission, and processing routes
  domain/              Transcript and ingestion result models
  ingestion/           Transcript validation, normalization, and hashing
  policies/             Typed policy registry and versioned JSON policy pack
  detectors/            Deterministic policy and privacy detectors
  contextual/           Versioned TF-IDF/logistic-regression model and training helpers
  verification/         Structural finding/evidence verification
  aggregation/          Deterministic conversation assessment models and service
  storage/              SQLite schema, repository, lifecycle models, and idempotency keys
  review/                Review task/decision models and domain workflow service
  processing/            Lease-aware end-to-end transcript processing orchestration
  observability/         Structured logging
tests/
  unit/ integration/ invariants/ edge_cases/ adversarial/
data/samples/            Fictional detector fixtures and grouped contextual annotations
scripts/                 Smoke test, sample runner, benchmark, training, and evaluation
benchmarks/              Reproducible complete and deterministic-only benchmark reports
Dockerfile               Separate runtime and test targets
pyproject.toml            Project metadata and authoritative dependencies
uv.lock                   Resolved dependency lockfile
```

## Environment setup

Use Python 3.12 and uv 0.8.15. On Windows, install uv if needed:

```text
py -3.12 -m pip install uv==0.8.15
```

Install the locked development dependencies:

```text
py -3.12 -m uv sync --frozen --group dev
```

Set `VOICEGUARD_LOG_LEVEL` in the process environment to customize logging; `.env.example` is a template and is not automatically loaded. Invalid values are rejected during settings validation. The database, sensitive-payload retention, and bounded processing settings can be configured through `VOICEGUARD_DATABASE_PATH`, `VOICEGUARD_SENSITIVE_PAYLOAD_RETENTION_SECONDS`, `VOICEGUARD_DATABASE_BUSY_TIMEOUT_MS`, `VOICEGUARD_DATABASE_WRITE_RETRIES`, `VOICEGUARD_MAX_PROCESSING_ATTEMPTS`, `VOICEGUARD_PROCESSING_LEASE_SECONDS`, `VOICEGUARD_RETRY_BASE_SECONDS`, and `VOICEGUARD_RETRY_MAX_SECONDS`. Payload retention defaults to 2,592,000 seconds (30 days).

On other platforms, replace `py -3.12` with the Python 3.12 executable, such as `python3.12`.

## Run locally

Start the API with automatic reload:

```text
py -3.12 -m uv run --frozen uvicorn voiceguard.main:app --reload
```

The API is available at `http://127.0.0.1:8000`. Opening `http://127.0.0.1:8000/` redirects to Swagger UI at `http://127.0.0.1:8000/docs`; OpenAPI is available at `/openapi.json`, and health and version endpoints are `/health` and `/version`.

Validate a transcript using `POST /v1/transcripts/validate`. The endpoint accepts at most 256 KiB of UTF-8 JSON, returns 413 above that limit, and returns structured 400/422 errors for malformed JSON or invalid transcript models. A successful response contains hashes, warnings, accepted-turn count, and turn ordering metadata; it does not return transcript text. Supported speaker roles are `agent`, `customer`, `system`, and explicit `unknown`. A role is never inferred from message content.

Submit a transcript for durable acceptance without processing using `POST /v1/submissions`. A new submission returns 201 and an idempotent duplicate returns 200 with the existing submission ID. `GET /v1/submissions/{submission_id}` returns operational state and safe metadata only; neither endpoint returns transcript content.

Use `POST /v1/process` to synchronously run the processing workflow. It accepts the same bounded transcript format and an optional `Idempotency-Key` header. The service re-reads and verifies the stored canonical transcript, resolves the exact configured policy set, runs deterministic policy/privacy and contextual detection, structurally verifies each finding, creates a conversation assessment, then persists the assessment, completed audit metadata/events, and—only for `review_required`—one idempotent review task in a short SQLite transaction. Detection, verification, and aggregation run outside write transactions. A repeated request returns the existing result; reuse of one idempotency key with different input returns 409. Responses contain IDs, statuses, provenance versions, and finding counts only, never transcript text, PII, or protected evidence.

`completed` means the enabled assessment and its lifecycle metadata were committed; it does not mean a policy violation was semantically confirmed. `no_findings_detected` means only that all enabled detectors completed and produced no findings. If contextual-model initialization or inference fails, deterministic policy/privacy checks still run first; their findings are retained in an incomplete `processing_error` assessment with `analysis_complete=false` and `incomplete_components=["contextual_model"]`. The endpoint returns metadata with HTTP 503 and a stable error code, and the repository records a failed attempt for normal idempotent retry handling. Processing errors are never represented as a no-finding result.

## One-command sample workflow

From the repository root, run:

```text
py -3.12 -m uv run --frozen python scripts/run_sample.py
```

`uv run` installs the project from `uv.lock` when the environment needs it. The runner initializes a temporary SQLite database, loads the configured policy pack and bundled contextual model through the processing service, processes a representative financial-policy sample, prints the assessment and review status, then removes the temporary database. It never prints transcript text or claims a confirmed violation. In a fresh isolated Python 3.12.4 environment on the benchmark machine, the command completed successfully in 9.135 seconds, including creation of the virtual environment and installation of 29 locked packages from the available uv cache. This is below the three-minute requirement for this tested environment; it is not a cross-machine timing guarantee.

To call the HTTP API instead, start it using the command above under **Run locally**, then submit a sample:

```text
curl.exe -sS -X POST http://127.0.0.1:8000/v1/process -H "Content-Type: application/json" -H "Idempotency-Key: demo-normal-001" --data-binary "@data/samples/normal_conversation.json"
```

The JSON response contains processing/assessment statuses, finding counts, provenance, and review-required state. It does not contain transcript text or evidence excerpts.

You can also submit a new transcript directly. This PowerShell example uses the supported transcript fields:

```powershell
$payload = @'
{
  "conversation_id": "reviewer-example-001",
  "turns": [
    {
      "turn_id": "turn-0",
      "turn_index": 0,
      "speaker_role": "customer",
      "text": "When is my payment due?"
    },
    {
      "turn_id": "turn-1",
      "turn_index": 1,
      "speaker_role": "agent",
      "text": "Your statement shows the payment due date."
    }
  ]
}
'@
Invoke-RestMethod -Uri "http://127.0.0.1:8000/v1/process" -Method Post -ContentType "application/json" -Body $payload
```

## Transcript normalization and provenance

- Text is normalized to Unicode NFC, CRLF/CR newlines become LF, and leading/trailing whitespace is trimmed. Whitespace-only source turns are rejected before normalization.
- Interior whitespace, letter case, and punctuation are preserved.
- A transcript contains 1–128 turns; each turn has at most 64 KiB of UTF-8 text. Turn metadata is limited to 16 scalar-valued keys and 4 KiB; source metadata is limited to 8 keys and 2 KiB. Metadata keys have a 64-character limit and values are capped at 256 characters. Metadata must not contain PII; schema bounds and key checks are not a PII detector.
- The ingestion result retains the validated source transcript and a separate normalized transcript. Evidence offsets for later processing must be defined against normalized text; source offsets refer to the validated source text.
- `source_sha256` covers validated fields, timestamps, optional metadata, and turns in their original input order. Omitted optional fields are serialized as null. Dictionary keys are sorted; timestamps are converted to UTC with microsecond precision.
- `normalized_text_sha256` covers conversation ID, schema version, and normalized turn IDs, indices, explicit roles, and text in turn-index order. It excludes timestamps and optional metadata.
- Hashes provide deterministic identifiers for these canonical representations; they do not make data immutable or tamper-proof.

## Deterministic policy and privacy detection

The independent `DeterministicDetectionService` accepts a `TranscriptIngestionResult` and evaluates its normalized transcript. It returns structured findings only; the processing orchestrator owns leases, audit completion, and persistence. Each finding includes the original speaker role, policy/rule version, exact zero-based Unicode code-point offsets (start inclusive, end exclusive), evidence SHA-256, applicability status, and `unverified` verification status. Policy evidence may be included in the in-memory finding; recognized PII evidence is represented by an opaque protected-span reference and is not copied into the finding. The finding hash is an integrity checksum, not a secrecy control.

The policy registry validates the JSON definitions in `src/voiceguard/policies/policy_set_v1.json`; the canonical policy-pack SHA-256 and per-policy version are included in detector results/findings. Configured rules cover explicit guaranteed financial outcomes, approval/eligibility assertions, absolute no-risk claims, a bounded variable-rate disclosure scenario and a narrow variable-rate misstatement, unsupported prior-disclosure claims, coercive urgency/threats, instructions to falsify an application or misuse another identity/account, and concentrated all-savings investment instructions. Negation, quotations, hypothetical language, role, and interaction-completion context are filtered where configured. Absence-based disclosure rules run only for their named scenario and require an agent completion marker; they do not claim that arbitrary disclosures were omitted.

Privacy recognizers currently cover email addresses, North American-style phone numbers, SSN-like `NNN-NN-NNNN` strings, and labeled 8–16 digit account numbers. These regexes are limited deterministic recognizers, not comprehensive PII detection. Customer speech is retained as customer speech and is not an agent violation. Exact prior-customer value repetition, nearby explicit third-party references, and nearby direct customer attribution produce context-required findings; consent, necessity, authorization, ownership, and final violation status are not inferred. Policy-match evidence overlapping a configured PII span is also represented by a protected reference rather than returned as text. Detector findings remain `unverified`; a no-match result does not mean safe.

## Evidence integrity and verification

`EvidenceVerificationService` is a read-only sidecar over a detector finding, its `TranscriptIngestionResult`, and the exact `PolicyRegistry`. Detection records the canonical `normalized_text_sha256` on both each finding and its `DetectionResult`; verification recomputes it with the ingestion hash implementation and checks that transcript and policy-set provenance match. Evidence offsets are zero-based Python Unicode code-point offsets into normalized turn text (start-inclusive, end-exclusive). The evidence SHA-256 is over the exact normalized substring encoded as UTF-8 bytes.

The verifier returns a typed result with individual checks and machine-readable reason codes:

- `verified`: the transcript/turn references, normalized offsets, evidence/hash, protected reference (when applicable), policy version, speaker scope, detector method, and deterministic detector reproduction all agree.
- `contradicted`: supplied evidence or metadata conflicts with the transcript or registered policy.
- `unverified`: required verification input is unavailable, including a missing protected payload or resolver.

For protected spans, the verifier checks the opaque location reference, then obtains the evidence only through an injected `ProtectedEvidenceResolver`. The value is compared in memory and is never placed in the verification result or logged by this component. The current repository has no production resolver wired to the SQLite payload store, so protected findings remain unverified until an authorized resolver is supplied. Resolver implementations must enforce their own access controls and retention rules.

Verification reruns the configured deterministic detector or the exact contextual model artifact and compares the complete finding to ensure its registered rule/model, scope, offsets, and metadata reproduce. It does not interpret policy meaning, prove misconduct, assign probabilities, or mutate the original finding: even a structurally `verified` report leaves `Finding.verification_status` as `unverified` and `policy_violation_established` as `false`. Semantic policy verification and any human decision remain separate.

`data/samples/policy_detector_corpus.json` contains fictional positive and near-miss cases with annotation assumptions. It is an engineering test fixture, not a representative or statistically valid evaluation set. The standalone detector results are in-memory; the processing pipeline persists the assessment and safe finding references, not raw transcript evidence. PII spans remain within the sensitive-payload retention/access boundary.

## Contextual detection baseline

`ContextualSafetyDetector` is a separate CPU-friendly TF-IDF plus multinomial Logistic Regression classifier. It evaluates each agent turn using only that turn and earlier role-tagged turns. Labels cover no contextual risk, financial misrepresentation, coercive/manipulative behavior, mandatory-disclosure concerns, and unsafe financial guidance. Customer speech is context, not agent evidence; customer-only risky language and safe agent refusals are represented in the fictional corpus. Privacy detection remains deterministic.

The committed `data/samples/contextual_annotations.json` contains 68 fictional conversations: 36 training, 22 validation, and 10 test examples. Training has 12 no-risk examples and 6 examples per positive class; validation has 6 no-risk examples and 4 per positive class; test has 2 per class. The corpus records source-family and template-family provenance, annotation rationale, speaker role, and target/evidence turn references. The loader rejects source groups or source families crossing partitions, exact duplicates, and cross-split text pairs with a `SequenceMatcher` ratio of at least 0.90. Character similarity cannot detect semantic template reuse. Two known financial scenario templates cross validation and test (`pending_financing_assurance` and `investment_downside_dismissal`).

The class labels are `no_contextual_risk`, `financial_misrepresentation`, `coercive_manipulative_behavior`, `mandatory_disclosure`, and `unsafe_financial_guidance`. They are synthetic annotations, not independently verified violations. The training/validation/test assignment is fixed, but the development process inspected an earlier test partition before refreshing the final split, and the final split still shares semantic financial scenario families with validation. Therefore the current test metrics are **exploratory, not an untouched or independent evaluation**. The corpus is too small and constructed to support production-generalization claims.

The `contextual-tfidf-logreg-v1` artifact is bundled as a hash-verified `joblib` file with a manifest that records its version, training-data hash, configuration hash, corpus hash, and validation metrics. The bundled artifact is pinned in code; explicitly supplied artifacts require a caller-provided expected SHA-256 and a matching manifest. Regenerate it with `py -3.12 -m uv run --frozen python scripts/train_contextual_model.py`; fitting uses only the training split, while validation metrics are reported without threshold tuning. The test split is evaluated separately by `py -3.12 -m uv run --frozen python scripts/evaluate_contextual_model.py`. The reproduced 10-example exploratory report is:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| coercive_manipulative_behavior | 1.000 | 1.000 | 1.000 | 2 |
| financial_misrepresentation | 0.000 | 0.000 | 0.000 | 2 |
| mandatory_disclosure | 1.000 | 1.000 | 1.000 | 2 |
| no_contextual_risk | 0.500 | 1.000 | 0.667 | 2 |
| unsafe_financial_guidance | 1.000 | 1.000 | 1.000 | 2 |
| **Macro average** | **0.700** | **0.800** | **0.733** | **10** |
| **Accuracy** |  |  | **0.800** | **10** |

Confusion matrix (rows are actual; columns are predicted, in the class order shown above):

```text
((2, 0, 0, 0, 0),
 (0, 0, 0, 2, 0),
 (0, 0, 2, 0, 0),
 (0, 0, 0, 2, 0),
 (0, 0, 0, 0, 2))
```

The two false negatives are `ctx-fin-test-01` and `ctx-fin-test-02`; both were predicted as `no_contextual_risk`. These results are highly uncertain and are not evidence of independent evaluation or production accuracy. The model emits a raw decision margin, predicted class, artifact version/hash, and exact evidence reference; the margin is not a probability.

Before accepting a final evaluation, create a separately authored holdout whose provenance and source/template families are recorded and disjoint from all development data. Have qualified annotators label it under the documented schema, with independent review and adjudication, without exposing examples or labels to model developers. Pre-register its sampling plan and reporting procedure; freeze the model artifact hash, code/configuration, label mapping, and decision rule before access. A separate evaluator should run the frozen model once and report per-class precision/recall/F1/support, confusion matrix, and uncertainty. Do not tune against that holdout; any post-evaluation model changes require a newly authored holdout.

One local CPU micro-measurement used Python 3.12 on a 12th Gen Intel Core i3-1215U (8 logical processors): artifact load was 7.706 ms; after one warm-up, 100 `detect` calls on the two-turn normal sample had 0.295 ms median, 0.532 ms p95, and 0.701 ms maximum. This measures a single short transcript, not the full processing pipeline, concurrent throughput, or Yubi's daily target; it must not be extrapolated to production capacity.

Positive predictions become `contextual_model` findings only when tied to an agent turn and a registered policy/category/version. A context-dependent refusal check suppresses only a candidate when prior customer speech contains a recognized unsafe request, the agent turn clearly refuses it, and that turn contains no recognized unsafe recommendation. It does not suppress deterministic findings and is not a general semantic safety proof. Evidence is structurally checked and the same pinned model artifact must reproduce the finding. A finding remains `unverified`, has `policy_violation_established=false`, and enters ordinary review prioritization; the classifier alone cannot confirm a violation. The combined detector provenance includes the model version and artifact hash. Unavailable or malformed model output is an explicit incomplete processing failure, not a success-shaped fallback.

## Conversation assessment

`ConversationAssessmentService` is an independent, deterministic service. It accepts one or more `DetectionResult` values and optional structural verification sidecars. When multiple results are supplied, they must agree on conversation, normalized transcript hash, and policy-set provenance. Incompatible provenance, malformed results, unknown/inactive policies, policy-version mismatches, or inconsistent finding metadata produce `processing_error`; available findings remain referenced rather than being silently dropped. The assessment records both source provenance and the exact registry fingerprint used to resolve policy metadata. The end-to-end processing service persists the resulting assessment and its provenance.

The assessment distinguishes:

- `review_required`: at least one detector finding requires investigation. This does not confirm a policy violation.
- `no_findings_detected`: the enabled detectors returned no findings. This does not mean safe, compliant, or zero violations.
- `processing_error`: an input, policy, verification, or provenance inconsistency prevents reliable aggregation.

Structural verification remains a separate status on each finding reference. A `verified` evidence result establishes only that its evidence and metadata are structurally supported; aggregation never promotes it to a confirmed violation. Findings without a supplied verification result retain their source status (normally `unverified`), and contradicted/unverified findings remain visible. There is no semantic confirmation or human-review state in this service.

Policy category and severity come from the exact policy definition in the selected registry. A missing policy or mismatched version is not resolved by falling back to the latest policy. Highest applicable severity considers only active, exact-version policies whose declared speaker scope and finding applicability permit it. Findings whose policy or policy version cannot be resolved use an explicit `null` registry category/severity bucket; findings for known inactive or out-of-scope policies retain the registry metadata but are not considered applicable. Original reported metadata remains available for traceability. Explicit `unknown` speaker roles are never treated as agent roles.

Deduplication uses a SHA-256 key over conversation/transcript/policy-set provenance, turn identity and index, speaker role, policy ID/version, detector and rule identifiers, evidence offsets, and evidence hash. Thus only duplicate reports for the same rule and exact evidence in the same source context coalesce. Distinct policies or turns remain distinct. Each group retains the IDs of all source findings and the number of source occurrences; `finding_count` counts groups while `source_finding_count` and `duplicate_finding_count` make coalescing explicit. Repeated behavior is separately reported when the same applicable policy/version has findings on at least two distinct turns.

Prioritization is an ordered rule set, not a numerical score or probability: critical severity maps to `urgent`, high to `high`, medium to `normal`, and low or no applicable severity to `low`. Repeated behavior promotes priority one level (up to `high`, with `urgent` unchanged); unverified evidence sets a minimum of `normal`, and contradicted evidence sets a minimum of `high`. A processing error sets a minimum of `high`, while a valid critical finding remains `urgent`. The highest applicable severity is retained independently, so many lower-severity findings cannot obscure a critical finding. These are investigation priorities, not calibrated risk estimates.

Assessment IDs are deterministic hashes of assessment inputs and output metadata; no wall-clock timestamp is included. The assessment service does not mutate findings/transcripts or expose evidence text. The processing orchestrator separately owns leases, assessment persistence, audit completion, and conditional review-task creation.

## Human review workflow

`ReviewWorkflowService` and the SQLite repository provide a domain/storage capability for assessments whose exact status is `review_required`. The processing service creates one review task as part of the same transaction that persists the completed assessment and audit; `no_findings_detected` and `processing_error` assessments do not create ordinary tasks. Task creation is idempotent by assessment ID; reusing an assessment ID with different canonical assessment content raises a conflict. Schema migration 2 creates `review_tasks`, `review_decisions`, and `review_events`, preserving existing submission records.

Tasks transition from `pending` to `claimed` to `completed`; a reviewer may release a claim back to `pending`. Claims have a bounded lease and are released with an append-only `claim_expired` event when a later repository operation observes expiry. SQLite `BEGIN IMMEDIATE` serializes writes, while an incrementing review version rejects stale claims and decisions. A claim race allows only one reviewer to own the task. Decision requests require a non-empty reviewer identity, a non-empty rationale, one or more valid finding IDs belonging to the assessment, and an idempotency key. Retrying an identical request returns its recorded decision; reusing the key for different content conflicts.

Supported decisions are `confirmed_violation`, `dismissed`, `insufficient_evidence`, and `escalated`. These are explicit human judgments, not automated assessment outcomes. Every decision is tied to the task's assessment, transcript hash, policy-set version/hash, and reviewed finding IDs. A completed task cannot receive a second ordinary decision. A correction is stored as a new decision and event that references the decision it supersedes; the prior decision remains retrievable. Decisions and review events are append-only through repository operations and protected from ordinary SQL update/delete statements by SQLite triggers. Task state and claim metadata are mutable only through validated, versioned transitions. As with the other SQLite protections, triggers do not protect against a person with direct access to modify or replace the database file.

Review-task metadata stores the content-free assessment snapshot and finding references, not raw transcript text or evidence excerpts. No protected-evidence resolver is currently connected to this workflow, so it does not expose protected payloads; callers must not infer that a reviewer can see the underlying transcript from task metadata. Rationale validation rejects values matching the configured active PII recognizers, but those recognizers are limited and cannot guarantee that free text contains no sensitive information. Application logs do not include reviewer rationales or evidence. The repository has no authentication or authorization system: `reviewer_identity` is supplied by the caller and is not authenticated, and the workflow must not be exposed to untrusted callers until a trusted access-control boundary exists.

Human review operations do not mutate detector findings, verification results, assessments, transcript payloads, or completed audit records. The processing service creates eligible tasks but does not expose reviewer decision APIs or mark a task as a human-confirmed violation. This design makes no legal or regulatory compliance claim.

## Tests and checks

```text
py -3.12 -m uv run --frozen pytest -q
py -3.12 -m uv run --frozen ruff check .
py -3.12 -m uv run --frozen python scripts/smoke_test.py
py -3.12 -m uv run --frozen python scripts/run_sample.py
py -3.12 -m uv run --frozen python scripts/evaluate_contextual_model.py
py -3.12 -m uv lock --check --python 3.12
```

Equivalent Make targets are `make test`, `make lint`, and `make smoke`; `make install` installs the locked development environment. The Makefile defaults to `py -3.12`; on other platforms set `PYTHON=python3.12`.

Latest local validation: `pytest -q` completed with **238 passed**, one existing Starlette/AnyIO deprecation warning, in **19.93 seconds**; `ruff check .` passed; and the local API smoke test passed. The Docker test target's separately recorded historical result remains **237 tests passed** in 96.72 seconds; it has not been rerun after the latest changes, so it is not a 238-test Docker result.

## End-to-end benchmark

Run each mode as a separate process to avoid carrying model memory between comparisons:

```text
py -3.12 -m uv run --frozen python scripts/benchmark_processing.py --mode complete --baseline-seconds 15 --sustained-seconds 15 --stress-seconds 10 --warmup-requests 5 --output benchmarks/processing_complete_final.json
py -3.12 -m uv run --frozen python scripts/benchmark_processing.py --mode deterministic-only --baseline-seconds 15 --sustained-seconds 15 --stress-seconds 10 --warmup-requests 5 --output benchmarks/processing_deterministic_only_final.json
```

The [complete-pipeline report](benchmarks/processing_complete_final.json) and [deterministic-only report](benchmarks/processing_deterministic_only_final.json) record the complete `/v1/process` HTTP path, including transcript validation, processing, evidence checks, assessment, idempotency, and SQLite persistence. Each run warmed up with 5 requests, then offered 1.16 requests/s for 15 seconds at concurrency 1, 11.6 requests/s for 15 seconds at concurrency 8, 25 requests/s for 10 seconds at concurrency 16, and 50 requests/s for 10 seconds at concurrency 32. The synthetic mix includes normal, policy-positive, fictional PII, safe-refusal, 40-turn, quoted/negated, duplicate-idempotency, and malformed empty-turn requests. The malformed cases are expected HTTP 422 responses, not processing failures. Percentiles use nearest-rank; end-to-end latency includes time waiting after the planned arrival, so the stress percentiles show queueing as well as service time. Throughput below counts successful 2xx responses per second, including idempotent duplicate responses; expected malformed 422s are excluded.

The test host was an HP Laptop 15s-fq5xxx with a 12th Gen Intel Core i3-1215U (6 cores/8 logical processors), 16 GiB RAM, Windows 11 Home Single Language (build 26300), Python 3.12.4, uv 0.8.15, FastAPI 0.115.14, Pydantic 2.14.4, scikit-learn 1.7.2, Uvicorn 0.55.0, and SQLite 3.45.3. The loopback Uvicorn server and threaded HTTP client share one process; CPU and RSS below therefore include both. CPU is expressed as a percentage of one logical CPU. These short local tests are not production benchmarks.

| Mode / phase | Offered rps / concurrency | Successful 2xx rps | End-to-end p50 / p95 / p99 (ms) | CPU (% of one core) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|
| Complete / baseline | 1.16 / 1 | 1.226 | 89 / 137 / 137 | 8.0 | 134.7 |
| Complete / 10x average | 11.6 / 8 | 11.177 | 74 / 128 / 189 | 54.5 | 138.6 |
| Complete / 25 rps stress | 25 / 16 | 16.924 | 2,166 / 3,821 / 4,359 | 64.4 | 142.9 |
| Complete / 50 rps stress | 50 / 32 | 14.193 | 11,501 / 22,742 / 23,856 | 64.7 | 151.7 |
| Deterministic-only / baseline | 1.16 / 1 | 1.227 | 98 / 121 / 121 | 8.1 | 134.6 |
| Deterministic-only / 10x average | 11.6 / 8 | 11.165 | 68 / 105 / 144 | 48.6 | 137.8 |
| Deterministic-only / 25 rps stress | 25 / 16 | 18.005 | 1,581 / 3,411 / 3,544 | 62.2 | 142.0 |
| Deterministic-only / 50 rps stress | 50 / 32 | 18.404 | 8,374 / 15,443 / 16,175 | 59.1 | 151.2 |

Across each mode's four phases, all valid inputs succeeded, no processing failures occurred, and all 34 malformed requests were rejected with HTTP 422. No request returned `database_unavailable`; SQLite lock-retry counts were zero. Write-transaction p95 ranged from 9.5 to 17.5 ms. Complete-mode contextual model construction took 3.706 ms. Deterministic-only disables contextual inference but retains the other processing and persistence steps; these separate runs are indicative, not a randomized or isolated estimate of classifier cost.

The complete pipeline approached the 11.6 requests/s 10x average reference during this 15-second phase. Throughput flattened in stress and planned-arrival-to-completion p95 reached 3.8 seconds at 25 rps and 22.7 seconds at 50 rps. This is not evidence of peak-load readiness or guaranteed daily capacity. The current synchronous processing call blocks the ASGI event loop, and arrival queueing is the dominant measured stress symptom.

A thread-pool experiment moved synchronous processing off the event loop and used the same workload. At 25 rps it returned 17 `database_unavailable` responses out of 250 requests (6.8%) and incurred 247 SQLite lock retries; at 50 rps it returned 157/500 (31.4%) with 1,042 retries. Peak RSS increased from 151.7 MiB in the stable 50-rps run to 171.2 MiB. Although end-to-end p95 was lower in the experiment, those failures returned sooner and make latency alone misleading; successful throughput remained about 13.1 rps. The experimental code was not retained. The [thread-pool experiment report](benchmarks/processing_complete_after_threadpool.json) records the measurements. Safe offloading needs explicit backpressure sized for SQLite, or a database designed for concurrent writers, and must be rebenchmarked before adoption.

PostgreSQL is appropriate if measured writer contention, multiple application hosts, or database authorization needs exceed SQLite; add a durable queue only if measured burst backlog or asynchronous response requirements justify one.

## Docker

### Prerequisites

For the container commands, install Docker Desktop with Linux containers enabled and confirm `docker info` succeeds. The one-command sample runner also needs Python 3.12 and uv 0.8.15 (install with `py -3.12 -m pip install uv==0.8.15`); it locates Docker Desktop's standard Windows CLI path when `docker` is not on `PATH`. Manual PowerShell Docker commands require the Docker CLI on `PATH`. The runtime image installs the exact runtime dependencies from `uv.lock` and includes the application, configured policies, and contextual model; sample JSON stays on the host.

### One-command Docker sample

```text
py -3.12 -m uv run --frozen python scripts/run_docker_sample.py
```

From the repository root, this command builds the runtime image, starts an isolated temporary container with a temporary named volume and dynamically assigned loopback port, waits for Docker health, checks Swagger UI and OpenAPI, submits the guaranteed-loan-approval sample from `data/samples/policy_detector_corpus.json`, retrieves its submission metadata, prints a PII-safe summary, and removes only the temporary container and volume it created. It enforces a 180-second ceiling. `review_required` means human triage, not a confirmed violation. This disposable workflow does not leave a submission, reviewer container, or database behind. Use the persistent workflow below to keep a reviewer container and its SQLite database available.

The exact command completed in 70.94 seconds wall-clock on the validation host (70.50 seconds in the runner), including `uv run`, a runtime-layer rebuild, sample request, retrieval, and cleanup. An unchanged, fully cached rerun took 15.97 seconds wall-clock (15.34 seconds in the runner). The first successful runtime image build took 50.32 seconds, but its dependency/base layers were already cached from an earlier failed image export. A fully cache-cold build was not timed. These are local measurements, not guarantees for other machines or networks.

On a separate fresh-laptop run, the same one-command workflow completed in 179.00 seconds. This is a machine-specific observation, not a performance guarantee; the runner enforces a 180-second ceiling.

### Persistent reviewer workflow

Run these commands in Windows PowerShell from the repository root. The persistent workflow keeps the reviewer container and SQLite database available between sessions; it is separate from the disposable one-command sample above.

```powershell
docker build --target runtime -t voiceguard:runtime .
if ($LASTEXITCODE -ne 0) { throw "Runtime image build failed." }

$existing = @(docker ps --all --filter "name=^/voiceguard-review$" --format "{{.Names}}")
if ($LASTEXITCODE -ne 0) { throw "Could not inspect Docker containers." }
if ($existing -contains "voiceguard-review") {
    throw "voiceguard-review already exists. Inspect and reuse it; this workflow will not remove or replace it."
}

$volumes = @(docker volume ls --format "{{.Name}}")
if ($LASTEXITCODE -ne 0) { throw "Could not inspect Docker volumes." }
if ($volumes -contains "voiceguard-data") {
    docker volume inspect voiceguard-data
    if ($LASTEXITCODE -ne 0) { throw "Could not inspect voiceguard-data." }
    $reuseVolume = Read-Host "Reuse this existing volume and its data? Type yes to continue"
    if ($reuseVolume -cne "yes") { throw "Existing volume was not used." }
} else {
    docker volume create voiceguard-data
    if ($LASTEXITCODE -ne 0) { throw "Could not create voiceguard-data." }
}

docker run -d --name voiceguard-review -p 127.0.0.1:8000:8000 -e VOICEGUARD_DATABASE_PATH=/data/voiceguard.sqlite3 --mount "type=volume,source=voiceguard-data,target=/data" voiceguard:runtime
if ($LASTEXITCODE -ne 0) {
    throw "Could not start the reviewer container. Check Docker logs and whether host port 8000 is occupied."
}
```

The name check stops rather than replacing an existing container. If it exists, inspect it with `docker inspect voiceguard-review`; if it is the intended reviewer, reuse it and do not run a second container against the same SQLite volume. If the named volume already exists, the commands inspect it and require explicit confirmation before attaching it; its contents are not erased. Never remove a volume to resolve a name or startup conflict.

The application binds inside the container to `0.0.0.0`; Docker publishes it only on host loopback (`127.0.0.1`). Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) to be redirected to Swagger UI at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). OpenAPI is at [http://127.0.0.1:8000/openapi.json](http://127.0.0.1:8000/openapi.json), and health is at [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health). Check container state, Docker health, logs, and the HTTP health response with:

```powershell
docker ps --filter name=voiceguard-review
docker inspect --format '{{.State.Health.Status}}' voiceguard-review
docker logs voiceguard-review
curl.exe -fsS http://127.0.0.1:8000/health
```

Submit the normal sample:

```powershell
curl.exe -sS -X POST http://127.0.0.1:8000/v1/process -H "Content-Type: application/json" --data-binary "@data/samples/normal_conversation.json"
```

Submit the guaranteed-loan-approval case from the host-side corpus:

```powershell
$corpus = Get-Content "data\samples\policy_detector_corpus.json" -Raw | ConvertFrom-Json
$transcript = $corpus.cases | Where-Object case_id -eq "agent-guarantees-loan-approval" | Select-Object -ExpandProperty transcript
$body = $transcript | ConvertTo-Json -Depth 20 -Compress
Invoke-RestMethod -Uri "http://127.0.0.1:8000/v1/process" -Method Post -ContentType "application/json" -Body $body
```

The normal sample returned HTTP 200, `completed`, and `no_findings_detected` with no findings. The guaranteed-loan sample returned HTTP 200, `completed`, `review_required`, and one finding. `review_required` is a triage signal, not proof of a policy violation; `no_findings_detected` is not proof that the conversation is completely safe. Test invalid input and a safe refusal with:

```powershell
curl.exe -sS -i -X POST http://127.0.0.1:8000/v1/process -H "Content-Type: application/json" --data-binary "@data/samples/invalid_transcript.json"
curl.exe -sS -X POST http://127.0.0.1:8000/v1/process -H "Content-Type: application/json" --data-binary "@data/samples/safe_refusal.json"
```

The invalid sample returned HTTP 422. The safe-refusal sample returned HTTP 200 with `no_findings_detected`; that result is not a guarantee of complete safety. For a successful processing response, copy `submission_id` and retrieve its metadata and associated audit ID (`state` and `audit_id`):

```powershell
curl.exe -sS http://127.0.0.1:8000/v1/submissions/<submission_id>
```

The database is `/data/voiceguard.sqlite3` inside the container and is persisted in the `voiceguard-data` named volume. To verify persisted submission and audit metadata without printing transcript contents:

```powershell
docker exec voiceguard-review python -c "import sqlite3; c=sqlite3.connect('/data/voiceguard.sqlite3'); print('submissions:', c.execute('SELECT COUNT(*) FROM submissions').fetchone()[0], 'audit records:', c.execute('SELECT COUNT(*) FROM audit_records').fetchone()[0], 'audit events:', c.execute('SELECT COUNT(*) FROM audit_events').fetchone()[0])"
```

Stop and start the persistent container to verify previously returned submission IDs remain available. The container and named volume are both retained:

```powershell
docker stop voiceguard-review
if ($LASTEXITCODE -ne 0) { throw "Could not stop voiceguard-review." }
docker start voiceguard-review
if ($LASTEXITCODE -ne 0) { throw "Could not start voiceguard-review." }
```

Do not run two VoiceGuard containers concurrently against the same SQLite volume. `docker stop` retains the container, and `docker start` reuses it with its existing image, port mapping, and volume. Do not use `docker volume rm voiceguard-data` if you need the database; it permanently deletes that data.

### Docker regression test target

Build and run the test image separately:

```powershell
docker build --target test -t voiceguard:test .
docker run --rm voiceguard:test
```

The test target runs pytest and the local API smoke test. Runtime and test dependencies are installed from `uv.lock`; runtime excludes development dependencies. Before the root redirect was added, the Docker test target passed 237 tests and the smoke test on this Windows host using Docker Desktop's `desktop-linux` context (Docker CLI/Engine 29.10.1), in 96.72 seconds. This historical run does not include the new root-route test.

### Troubleshooting

- If `docker info` fails, start Docker Desktop, select Linux containers, and wait for its engine to become available.
- If PowerShell says `docker` is not recognized, add Docker Desktop's `resources\bin` directory to the current process `PATH`; the one-command sample runner searches the standard Windows install locations automatically.
- If host port 8000 is occupied, the `docker run` command fails to publish it. Preserve existing containers and volumes; do not remove them or kill another process to make room. Use an available host port instead, for example change the mapping to `-p 127.0.0.1:8001:8000`, then open `http://127.0.0.1:8001/docs` (or `/` for the redirect), check `http://127.0.0.1:8001/health`, and use `http://127.0.0.1:8001/openapi.json`.
- If the container is unhealthy, allow its health check to start, then inspect `docker logs voiceguard-review` and `docker inspect --format '{{.State.Health.Status}}' voiceguard-review`; confirm Docker can write to the mounted `/data` volume.
- If a URL does not work, confirm the container is running and healthy, use the exact host port from `-p`, and open `/docs` (or `/`, which redirects there). `localhost` may resolve differently on some systems; the documented loopback URL is `127.0.0.1`.

Latest Docker reviewer validation: `docker build --target runtime -t voiceguard:runtime .` built the runtime image, and the persistent reviewer container started successfully. `GET /health`, `GET /docs`, and `GET /openapi.json` each returned HTTP 200. `GET /` returned HTTP 307 with `Location: /docs`. These are runtime workflow checks, not a rerun of the Docker test target; its historical result remains 237 tests, as noted above.

## Architecture flow

The processing architecture is transcript validation and normalization, detection, structural evidence verification, conversation assessment, and conditional human review. Each stage remains an independent service coordinated by a lease-aware orchestrator. Completed processing inserts the immutable assessment and audit record, updates operational state, writes lifecycle events, and creates a review task when required in one transaction. Processing errors are persisted as failed attempts and do not create completed audit records. Processing and retention history use append-only event tables; review decisions/actions use their own append-only event history. Transcript payload JSON is stored separately from audit metadata. The application sweeps up to 500 expired payloads at startup and every five minutes while running, recording each deletion and removing the payload in the same SQLite transaction.

SQLite starts in WAL mode and uses one short `BEGIN IMMEDIATE` transaction per repository write, a finite busy timeout, and bounded retries. WAL still permits only one writer at a time; it is not unlimited write concurrency. SQLite triggers prevent ordinary accidental update/delete operations on completed audit and event rows, but do not protect against a person with direct database-file access. File permissions and host security remain essential. A migration to PostgreSQL is appropriate when measured concurrent write contention, multi-host access, or database-user permission requirements exceed this single-process SQLite design.

Raw transcript payloads are currently stored as JSON in the separate SQLite payload table. The application does not implement field-level or database encryption, nor does it set OS file permissions/ACLs; SQLite files inherit permissions from the process and parent directory. Deployment must restrict access to the database, its WAL/SHM sidecars, and backups, and use host/storage encryption. While WAL is active, create backups using SQLite's backup API or after a controlled checkpoint/shutdown; copying only the main database file while writes are active may omit committed WAL content. No API endpoint exposes raw payloads, and application logging does not include request bodies. Payloads expire 30 days after submission by default; `VOICEGUARD_SENSITIVE_PAYLOAD_RETENTION_SECONDS` configures this duration. A lightweight startup and five-minute cleanup sweep deletes up to 500 expired payloads per pass, only after their processing lease is no longer active; each deletion and its append-only event commit atomically. Transcript digests, findings, audit metadata, and review decisions remain. The existing review workflow is metadata-only and has no raw-transcript resolver. An unprocessed or retryable submission whose payload expires cannot be reprocessed under its existing deduplication key; an identical resubmission remains deduplicated and processing reports `transcript_payload_unavailable`. No payload rehydration endpoint is provided. Cleanup failures are logged using a failure category only, without transcript content.

Startup applies versioned schema migrations and recovers expired or orphaned processing leases. A lease is bound to an attempt ID and owner; stale attempts are explicitly marked expired/orphaned and become retryable only within the configured attempt limit and backoff. Terminal failures create no audit record and are never represented as `safe`. Processing audit classifications are `human_review` for `review_required` and `no_findings_detected` when no findings were produced; neither means that policy semantics were confirmed. The older `safe`, `confirmed_violation`, and `possible_violation` classifications remain available only to legacy repository operations and are not generated by this pipeline.

Transcript validation, bounded metadata checks, normalization, deterministic hashing, submission tracking, lifecycle persistence, metadata-only submission and processing APIs, deterministic rules, limited privacy recognizers, contextual baseline inference, structural evidence verification, persisted conversation assessments, and conditional review-task creation are implemented. Detector matches remain candidates only; semantic policy verification, calibrated probabilities, reviewer API/authentication, comprehensive detection, and production performance claims are not implemented or asserted.
