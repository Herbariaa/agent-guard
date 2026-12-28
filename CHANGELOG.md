# Changelog

## v0.3.0 — 2026-12-29

- Added idempotency key storage for explicitly retryable write tools (#2): `IdempotencyStore` interface (`acquire` / `complete` / `release`), thread-safe `InMemoryIdempotencyStore` with optional `ttl_s` expiry and `max_entries` eviction, and `fingerprint_call`.
- Added `Tool(idempotency_key_param=...)`: the declared key argument becomes required and must be a non-empty string; it is excluded from the request fingerprint and reused by every retry. Declaring a key does not change the default no-retry behavior for writes.
- Added `idempotency_store` to `GuardedAgent` and `AsyncGuardedAgent`. A repeated key with the same tool and arguments returns the stored result as `Observation(replayed=True, attempts=0)` without executing the tool or asking for approval again; the same key with different arguments or tool returns `idempotency_conflict`; a key still in flight returns `idempotency_in_progress`. Failed, denied, timed-out or exhausted calls release the reservation.
- Added idempotency trace events (`idempotency_acquired`, `idempotency_stored`, `idempotency_replay`, `idempotency_conflict`) and `Observation.replayed`.
- Added `examples/langgraph_approval_demo.py` (#3): an offline, API-key-free LangGraph example that wraps approval in an `interrupt()` node and `GuardedAgent` in a second node, showing denial, approval/resume and idempotent replay across threads. Added the optional `langgraph` extra and 17 LangGraph tests, plus 20 idempotency tests (74 total).

## v0.2.0 — 2026-12-28

- Added `AsyncGuardedAgent`: an asyncio-native runtime with the same policy, approval, budget, retry and trace guarantees as the synchronous runtime (#1).
- Added hard per-tool timeouts. Coroutine tools run as independent asyncio tasks and are cancelled at the deadline (with a short cleanup grace period before the task is reported as timed out); blocking synchronous tools run in daemon worker threads and the run returns promptly without waiting for them.
- Added `Tool.timeout_s` for per-tool deadlines and `AsyncGuardedAgent(tool_timeout_s=..., cleanup_grace_s=...)` with a default 30s deadline.
- Timeouts surface as the explicit, non-retryable `tool_timeout` error code and a `tool_timeout` trace event; the `Observation` records `attempts=1` and the deadline.
- Added `Tool.ainvoke`; sync tools keep working unchanged inside the async runtime. Planners and approval handlers may be either synchronous callables or coroutine functions.
- Added `examples/async_timeout_demo.py` and 10 async runtime tests (37 total).

## v0.1.0 — 2026-12-26

- Initial public release: tool registry and argument validation, risk-aware policy, fail-closed approval, run budgets, transient-only retries, redacted JSONL audit trace, JsonLLMPlanner, offline due-diligence demo, 27 tests.
