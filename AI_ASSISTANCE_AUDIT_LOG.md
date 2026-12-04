# AI Assistance Audit Log

This log records genuine AI-assisted implementation and validation defects
identified across VoiceGuard's safety and reliability work, performance
benchmarking, and submission documentation, together with their diagnoses and
corrections.

Tools used for this performance/documentation task: GitHub Copilot via Copilot
SDK in VS Code, PowerShell, uv, Ruff, pytest, and the repository's benchmark
scripts.

| Defect observed | Correction |
|---|---|
| Refusal suppression examined only the first matching unsafe recommendation. A negated phrase in a refusal could hide a later unsafe recommendation in the same turn. | Changed the guard to inspect all matching recommendations and reject suppression if any is unnegated. Added a mixed refusal/unsafe-advice regression. |
| The prediction schema used `Literal` without importing it, causing import-time failure. | Added the missing typing import and validated by importing/running the contextual test module. |
| The contextual artifact's package hash pin also rejected explicitly generated temporary artifacts used by the existing artifact-reproducibility test. | Kept the bundled artifact pinned and required an explicit expected SHA-256 for custom artifacts. The processing service and verifier continue to require the pinned production version and hash. |
| The verifier was changed to compare a contextual finding against the pinned model hash, but the constant was initially not imported; verification raised `NameError`. | Imported the constant and reran evidence, model-provenance, and integration tests. |
| A new unit regression referenced `ContextualLabel` without importing it. | Added the model import before running the focused suite. |
| The initial benchmark draft imported contextual model types/constants from the aggregation module and omitted the `tempfile` import. Review found the incorrect module path; Ruff reported the missing name before the benchmark was run. | Imported contextual symbols from `voiceguard.contextual.models`, added `tempfile`, and ran a benchmark smoke test. |
| The initial request scheduler regenerated arrival times from request indices divided by the phase duration, which did not preserve the requested arrival-rate offsets. | Rebased each precomputed due-time offset exactly once onto the execution clock. The final reports record offered rate and actual completion throughput separately. |
| A combined complete/deterministic run in one Python process could retain allocator/model memory between modes and bias the resource comparison. | Ran and documented each measured mode in a separate process; the output files are independent runs. |
| An experimental API change offloaded synchronous processing to the default thread pool without a SQLite-aware concurrency limit. Under stress this caused 17/250 and 157/500 `database_unavailable` responses at 25 and 50 rps, respectively, with 247 and 1,042 SQLite lock retries. | Reverted the offload and initialization-lock changes; retained the stable synchronous route. Recorded the experiment and its limitations in `benchmarks/processing_complete_after_threadpool.json` and the performance documentation. A future offload must add measured backpressure or use a database that supports concurrent writers. |

No test examples, held-out labels, or metrics were used to tune model
parameters. The artifact refresh used the existing fixed training
configuration and training split only; the held-out evaluation was run only
for reporting.
