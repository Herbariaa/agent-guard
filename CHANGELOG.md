# Changelog

## v0.2.0 — 2026-12-28

- Added `AsyncGuardedAgent`: an asyncio-native runtime with the same policy, approval, budget, retry and trace guarantees as the synchronous runtime (#1).
- Added hard per-tool timeouts. Coroutine tools run as independent asyncio tasks and are cancelled at the deadline (with a short cleanup grace period before the task is reported as timed out); blocking synchronous tools run in daemon worker threads and the run returns promptly without waiting for them.
- Added `Tool.timeout_s` for per-tool deadlines and `AsyncGuardedAgent(tool_timeout_s=..., cleanup_grace_s=...)` with a default 30s deadline.
- Timeouts surface as the explicit, non-retryable `tool_timeout` error code and a `tool_timeout` trace event; the `Observation` records `attempts=1` and the deadline.
- Added `Tool.ainvoke`; sync tools keep working unchanged inside the async runtime. Planners and approval handlers may be either synchronous callables or coroutine functions.
- Added `examples/async_timeout_demo.py` and 10 async runtime tests (37 total).

## Unreleased

- [ ] Idempotency key storage for explicitly retryable write tools (#2)
- [ ] LangGraph node wrapper example (#3)

## v0.1.0 — 2026-12-26

- Initial public release: tool registry and argument validation, risk-aware policy, fail-closed approval, run budgets, transient-only retries, redacted JSONL audit trace, JsonLLMPlanner, offline due-diligence demo, 27 tests.
