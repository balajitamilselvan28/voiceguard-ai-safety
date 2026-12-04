# Problem Number and Title: Problem 4 – AI Voice Agent Safety & Invariant Verification

- **Candidate Name:** Balaji T
- **Institution:** College of Engineering, Guindy, Anna University
- **College Roll Number:** 2023103090
- **GitHub Repository:** [https://github.com/balajitamilselvan28/voiceguard-ai-safety](https://github.com/balajitamilselvan28/voiceguard-ai-safety)

**Target Commit SHA:** [PENDING: to be supplied through external submission details after the final commit is created]

The exact frozen target commit SHA will be provided through the external submission details after the final commit is created. It is not embedded here because changing this file to include that commit's SHA would change the commit.

## 1. Problem Definition

VoiceGuard processes financial-services voice-agent transcripts to identify configured policy and privacy risks, preserve evidence provenance, and route uncertain findings for human review. It is a triage system, not a guarantee of safety or a semantic finding of misconduct.

## 2. Solution Approach with Use Case

A transcript is validated, normalized, and hashed; deterministic policy/privacy checks and a contextual classifier run; findings receive structural evidence checks; an assessment and eligible review task are persisted. Example: an agent promises guaranteed loan approval, yielding a review-required result with evidence references. Review decisions are not exposed through an authenticated API.

## 3. User Interface Design wherever applicable

No graphical interface is implemented. FastAPI provides health/version, transcript validation, submission/status, and processing endpoints with metadata-only responses. `/docs` exposes the OpenAPI interface.

## 4. System Architecture & Technical Approach

Python 3.12, FastAPI, Pydantic, scikit-learn TF-IDF/logistic regression, SQLite/WAL, and uv/`uv.lock`. The modular monolith stores transcript payloads separately from append-only audit events, with configurable 30-day default expiry; audit metadata and review decisions remain after payload deletion. Expired unprocessed submissions remain deduplicated and cannot be reprocessed under the same key; no payload rehydration endpoint exists. Contextual predictions remain unverified candidates; no calibrated probabilities or semantic confirmation are claimed.

## 5. Invariants, Concurrency & Edge Conditions

Customer or unknown-speaker speech cannot establish an agent violation. Processing errors or unavailable contextual analysis produce incomplete results, never a clean/no-findings fallback. Idempotency and unique constraints protect repeated submissions. SQLite uses short `BEGIN IMMEDIATE` writes, WAL, a 250 ms busy timeout, and two bounded retries; it still serializes writers.

## 6. Empirical Benchmarks & Performance Metrics

Windows 11; HP Laptop 15s-fq5xxx, Core i3-1215U (6 cores/8 logical CPUs), 16 GiB RAM; Python 3.12.4, uv 0.8.15, FastAPI 0.115.14, Uvicorn 0.55.0, SQLite 3.45.3. Loopback `/v1/process` used 5 warm-ups, 15-second baseline/10× phases, and 10-second stress phases. Complete pipeline successful 2xx throughput was 1.226, 11.177, 16.924, and 14.193 rps; at offered 11.6 rps p50/p95/p99 were 74/128/189 ms; at 50 rps they were 11,501/22,742/23,856 ms. Peak combined CPU was 64.7% of one logical CPU and RSS 151.7 MiB. No processing failures or SQLite retries; expected malformed requests returned 422. Results are short local measurements, not peak-load guarantees.

The 10-example exploratory test set, drawn from the 68-example corpus, produced accuracy 0.800 and macro-F1 0.733; this is not an independent holdout evaluation. Both financial-misrepresentation cases were missed (recall 0/2). No test examples were tuned against.

## 7. Trade-Off Analysis & Scalability Limits

100,000 daily calls average about 1.16 rps; 11.6 rps is a 10× average reference, not an official peak limit. Stable synchronous processing shows severe queueing under stress. A thread-pool experiment caused SQLite `database_unavailable` responses for 6.8% of requests at 25 rps and 31.4% at 50 rps; it was rejected. SQLite remains a single-writer bottleneck; offloading needs measured backpressure or PostgreSQL. The local sample ran in 9.135 seconds. Docker Desktop 4.101.0 / Engine 29.10.1 validated runtime, API cases, and named-volume restart. The one-command Docker sample took 70.94 seconds including a runtime-layer rebuild, or 15.97 seconds with a fully cached build. The first successful image build had base/dependency layers already cached; a fully cache-cold build was not measured.

## 8. AI Assistance Audit Log

Implementation used GitHub Copilot via Copilot SDK in VS Code, with PowerShell, uv, Ruff, and pytest for execution and validation. Review found wrong contextual imports and a scheduler that did not preserve offered-rate offsets; Ruff also caught a missing `tempfile` import. The code was corrected and smoke-tested before full measurements. Full entries are in [AI_ASSISTANCE_AUDIT_LOG.md](./AI_ASSISTANCE_AUDIT_LOG.md).
