from __future__ import annotations

import asyncio
import threading

import pytest

from agent_guard import (
    AsyncGuardedAgent,
    CallTool,
    Finish,
    GuardedAgent,
    IdempotencyRecord,
    IdempotencyReservation,
    IdempotencyStore,
    InMemoryIdempotencyStore,
    Policy,
    RiskLevel,
    Tool,
    ToolRegistry,
    TransientToolError,
)
from agent_guard.idempotency import fingerprint_call


class ScriptedPlanner:
    def __init__(self, actions):
        self.actions = list(actions)

    def __call__(self, state, tools):
        if not self.actions:
            return Finish(answer="done")
        return self.actions.pop(0)


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _agent(tools, actions, **kwargs):
    return GuardedAgent(ToolRegistry(tools), ScriptedPlanner(actions), **kwargs)


def _pay_tool(calls, *, retryable=True, risk=RiskLevel.SIDE_EFFECT):
    """A keyed write tool that records (amount, key) for every real execution."""

    def pay(amount, idempotency_key):
        calls.append((amount, idempotency_key))
        return {"receipt": f"R-{len(calls)}", "amount": amount}

    return Tool(
        "pay",
        pay,
        risk=risk,
        required=("amount",),
        retryable=retryable,
        idempotency_key_param="idempotency_key",
    )


# ------------------------------------------------------------ tool declaration
def test_tool_declares_idempotency_key_param_and_requires_it() -> None:
    tool = _pay_tool([])
    assert tool.idempotency_key_param == "idempotency_key"
    assert tool.retryable is True
    info = tool.info()
    assert info.idempotency_key_param == "idempotency_key"
    assert "idempotency_key" in info.required or info.idempotency_key_param == "idempotency_key"

    with pytest.raises(ValueError, match="missing required args: idempotency_key"):
        tool.validate({"amount": 10})
    with pytest.raises(ValueError, match="non-empty string"):
        tool.validate({"amount": 10, "idempotency_key": "  "})
    with pytest.raises(ValueError, match="non-empty string"):
        tool.validate({"amount": 10, "idempotency_key": 123})
    with pytest.raises(ValueError, match="non-empty parameter name"):
        Tool("other", lambda: None, idempotency_key_param=" ")
    # declared key is auto-allowed and forwarded to the function
    assert tool.invoke({"amount": 10, "idempotency_key": "k1"}) == {"receipt": "R-1", "amount": 10}


def test_declaring_a_key_does_not_make_a_write_tool_retryable() -> None:
    calls = []

    def pay(amount, idempotency_key):
        calls.append(idempotency_key)
        raise TransientToolError("ambiguous write outcome")

    tool = Tool(
        "pay",
        pay,
        risk=RiskLevel.SIDE_EFFECT,
        required=("amount",),
        idempotency_key_param="idempotency_key",
    )
    assert tool.retryable is False
    agent = _agent(
        [tool],
        [CallTool("pay", {"amount": 10, "idempotency_key": "k1"}), Finish("done")],
        policy=Policy(max_retries=3, approval_at_or_above=None),
    )
    result = agent.run("goal")
    observation = result.observations[0]
    assert observation.ok is False and observation.error_code == "tool_error"
    assert observation.attempts == 1
    assert calls == ["k1"]  # default no-retry behavior is preserved


# ----------------------------------------------------------- replay & conflict
def test_duplicate_call_with_same_key_replays_without_side_effect() -> None:
    calls = []
    args = {"amount": 10, "idempotency_key": "order-1"}
    agent = _agent(
        [_pay_tool(calls)],
        [CallTool("pay", dict(args)), CallTool("pay", dict(args)), Finish("done")],
        policy=Policy(approval_at_or_above=None),
    )
    result = agent.run("goal")
    first, second = result.observations
    assert first.ok and first.replayed is False and first.attempts == 1
    assert second.ok and second.replayed is True and second.attempts == 0
    assert second.result == first.result == {"receipt": "R-1", "amount": 10}
    assert calls == [(10, "order-1")]  # the tool ran exactly once
    assert result.usage["tool_calls"] == 1  # a replay costs no tool budget
    kinds = [event["kind"] for event in result.trace]
    assert kinds.count("idempotency_acquired") == 1
    assert kinds.count("idempotency_stored") == 1
    assert kinds.count("idempotency_replay") == 1
    assert kinds.count("tool_attempt") == 1


def test_same_key_with_different_arguments_conflicts_and_does_not_execute() -> None:
    calls = []
    agent = _agent(
        [_pay_tool(calls)],
        [
            CallTool("pay", {"amount": 10, "idempotency_key": "order-1"}),
            CallTool("pay", {"amount": 99, "idempotency_key": "order-1"}),
            CallTool("pay", {"amount": 10, "idempotency_key": "order-1"}),
            Finish("done"),
        ],
        policy=Policy(approval_at_or_above=None),
    )
    result = agent.run("goal")
    ok, conflict, replay = result.observations
    assert ok.ok is True
    assert conflict.ok is False and conflict.error_code == "idempotency_conflict"
    assert conflict.attempts == 0 and conflict.replayed is False
    assert calls == [(10, "order-1")]  # conflict never reaches the tool
    # the original record is untouched, so the original payload still replays
    assert replay.ok is True and replay.replayed is True and replay.result == ok.result
    event = next(e for e in result.trace if e["kind"] == "idempotency_conflict")
    assert event["reason"] == "payload_mismatch" and event["error_code"] == "idempotency_conflict"
    assert result.status == "completed"  # the planner can recover from a conflict


def test_same_key_on_a_different_tool_conflicts() -> None:
    calls = []

    def refund(amount, idempotency_key):
        calls.append(("refund", amount))
        return "refunded"

    pay = _pay_tool(calls)
    refund_tool = Tool(
        "refund",
        refund,
        risk=RiskLevel.SIDE_EFFECT,
        required=("amount",),
        idempotency_key_param="idempotency_key",
    )
    agent = _agent(
        [pay, refund_tool],
        [
            CallTool("pay", {"amount": 10, "idempotency_key": "shared-key"}),
            CallTool("refund", {"amount": 10, "idempotency_key": "shared-key"}),
            Finish("done"),
        ],
        policy=Policy(approval_at_or_above=None),
    )
    result = agent.run("goal")
    assert result.observations[1].error_code == "idempotency_conflict"
    assert calls == [(10, "shared-key")]


def test_different_keys_and_arg_order_are_handled_by_fingerprint() -> None:
    calls = []
    tool = Tool(
        "pay",
        lambda amount, currency, idempotency_key: calls.append(idempotency_key) or "ok",
        risk=RiskLevel.SIDE_EFFECT,
        required=("amount", "currency"),
        idempotency_key_param="idempotency_key",
    )
    agent = _agent(
        [tool],
        [
            CallTool("pay", {"amount": 10, "currency": "CNY", "idempotency_key": "k1"}),
            CallTool("pay", {"currency": "CNY", "amount": 10, "idempotency_key": "k1"}),
            CallTool("pay", {"amount": 10, "currency": "CNY", "idempotency_key": "k2"}),
            Finish("done"),
        ],
        policy=Policy(approval_at_or_above=None),
    )
    result = agent.run("goal")
    assert [o.replayed for o in result.observations] == [False, True, False]
    assert calls == ["k1", "k2"]
    # the key itself is excluded from the payload fingerprint
    assert fingerprint_call("pay", {"amount": 10, "idempotency_key": "a"}, exclude=("idempotency_key",)) == fingerprint_call(
        "pay", {"amount": 10, "idempotency_key": "b"}, exclude=("idempotency_key",)
    )
    assert fingerprint_call("pay", {"amount": 10}, exclude=("idempotency_key",)) != fingerprint_call(
        "pay", {"amount": 11}, exclude=("idempotency_key",)
    )


def test_non_json_argument_values_still_get_a_stable_fingerprint() -> None:
    value = object()
    assert fingerprint_call("t", {"x": value}) == fingerprint_call("t", {"x": value})


# ------------------------------------------------------ retries & reservations
def test_explicit_retry_reuses_the_same_key_and_success_is_stored() -> None:
    keys = []
    sleeps = []

    def charge(amount, idempotency_key):
        keys.append(idempotency_key)
        if len(keys) < 3:
            raise TransientToolError("gateway timeout")
        return {"charged": amount}

    tool = Tool(
        "charge",
        charge,
        risk=RiskLevel.SIDE_EFFECT,
        required=("amount",),
        retryable=True,
        idempotency_key_param="idempotency_key",
    )
    agent = _agent(
        [tool],
        [CallTool("charge", {"amount": 5, "idempotency_key": "ch-1"}), Finish("done")],
        policy=Policy(max_retries=2, retry_backoff_s=0.5, approval_at_or_above=None),
        sleeper=sleeps.append,
    )
    result = agent.run("goal")
    observation = result.observations[0]
    assert observation.ok is True and observation.attempts == 3 and observation.replayed is False
    assert keys == ["ch-1", "ch-1", "ch-1"]
    assert sleeps == [0.5, 1.0]
    assert [e["kind"] for e in result.trace].count("idempotency_acquired") == 1
    assert [e["kind"] for e in result.trace].count("idempotency_stored") == 1

    # a planner-level retry afterwards replays the stored result
    again = _agent(
        [tool],
        [CallTool("charge", {"amount": 5, "idempotency_key": "ch-1"}), Finish("done")],
        policy=Policy(approval_at_or_above=None),
        idempotency_store=agent.idempotency_store,
    )
    replayed = again.run("goal").observations[0]
    assert replayed.replayed is True and replayed.result == {"charged": 5}
    assert keys == ["ch-1", "ch-1", "ch-1"]  # no fourth execution


def test_failed_call_releases_reservation_so_the_key_can_be_retried() -> None:
    calls = []

    def flaky(amount, idempotency_key):
        calls.append(idempotency_key)
        if len(calls) == 1:
            raise TransientToolError("first attempt really failed")
        return "ok"

    tool = Tool(
        "flaky",
        flaky,
        risk=RiskLevel.SIDE_EFFECT,
        required=("amount",),
        retryable=True,
        idempotency_key_param="idempotency_key",
    )
    agent = _agent(
        [tool],
        [
            CallTool("flaky", {"amount": 1, "idempotency_key": "k"}),
            CallTool("flaky", {"amount": 1, "idempotency_key": "k"}),
            Finish("done"),
        ],
        policy=Policy(max_retries=0, approval_at_or_above=None),
    )
    result = agent.run("goal")
    failed, succeeded = result.observations
    assert failed.ok is False and failed.error_code == "retries_exhausted"
    assert succeeded.ok is True and succeeded.replayed is False
    assert calls == ["k", "k"]


def test_approval_denial_releases_reservation_and_replay_does_not_reask() -> None:
    calls = []
    prompts = []
    decisions = iter([False, True])

    def approver(request):
        prompts.append(request)
        return next(decisions)

    args = {"amount": 7, "idempotency_key": "order-7"}
    agent = _agent(
        [_pay_tool(calls)],
        [CallTool("pay", dict(args)), CallTool("pay", dict(args)), CallTool("pay", dict(args)), Finish("done")],
        policy=Policy(approval_at_or_above=RiskLevel.SIDE_EFFECT),
        approval_handler=approver,
    )
    result = agent.run("goal")
    denied, executed, replayed = result.observations
    assert denied.error_code == "approval_denied" and denied.approved is False
    assert executed.ok is True and executed.approved is True and executed.replayed is False
    assert replayed.ok is True and replayed.replayed is True
    assert calls == [(7, "order-7")]
    assert len(prompts) == 2  # the replay did not request approval again


def test_policy_and_validation_still_apply_before_a_replay() -> None:
    calls = []
    store = InMemoryIdempotencyStore()
    first = _agent(
        [_pay_tool(calls)],
        [CallTool("pay", {"amount": 3, "idempotency_key": "k"}), Finish("done")],
        policy=Policy(approval_at_or_above=None),
        idempotency_store=store,
    )
    assert first.run("goal").observations[0].ok is True

    denied = _agent(
        [_pay_tool(calls)],
        [CallTool("pay", {"amount": 3, "idempotency_key": "k"}), Finish("done")],
        policy=Policy(approval_at_or_above=None, denied_tools=frozenset({"pay"})),
        idempotency_store=store,
    )
    assert denied.run("goal").observations[0].error_code == "tool_not_allowed"
    invalid = _agent(
        [_pay_tool(calls)],
        [CallTool("pay", {"amount": 3, "idempotency_key": "k", "extra": 1}), Finish("done")],
        policy=Policy(approval_at_or_above=None),
        idempotency_store=store,
    )
    assert invalid.run("goal").observations[0].error_code == "invalid_arguments"
    assert calls == [(3, "k")]


# -------------------------------------------------------------------- the store
def test_in_memory_store_ttl_expiry_allows_a_fresh_execution() -> None:
    clock = FakeClock()
    store = InMemoryIdempotencyStore(ttl_s=10.0, clock=clock)
    calls = []
    args = {"amount": 4, "idempotency_key": "ttl-key"}

    def run_once():
        agent = _agent(
            [_pay_tool(calls)],
            [CallTool("pay", dict(args)), Finish("done")],
            policy=Policy(approval_at_or_above=None),
            idempotency_store=store,
        )
        return agent.run("goal").observations[0]

    first = run_once()
    clock.advance(9.9)
    assert run_once().replayed is True
    clock.advance(0.2)  # record is now expired
    fresh = run_once()
    assert fresh.replayed is False and fresh.result != first.result
    assert len(calls) == 2


def test_in_memory_store_rejects_conflicts_and_reports_in_progress() -> None:
    store = InMemoryIdempotencyStore()
    assert store.acquire("k", "fp-1").status == "acquired"
    in_progress = store.acquire("k", "fp-1")
    assert in_progress.status == "in_progress" and in_progress.record is None
    assert store.acquire("k", "fp-2").status == "conflict"
    store.complete("k", {"done": True})
    replay = store.acquire("k", "fp-1")
    assert replay.status == "replay" and isinstance(replay.record, IdempotencyRecord)
    assert replay.record.result == {"done": True}
    # release never removes a completed record
    store.release("k")
    assert store.acquire("k", "fp-1").status == "replay"
    with pytest.raises(ValueError):
        store.acquire("", "fp")
    with pytest.raises(KeyError):
        store.complete("missing", None)
    with pytest.raises(ValueError):
        InMemoryIdempotencyStore(ttl_s=0)
    with pytest.raises(ValueError):
        InMemoryIdempotencyStore(max_entries=0)


def test_store_max_entries_evicts_completed_records_but_not_in_flight_ones() -> None:
    store = InMemoryIdempotencyStore(max_entries=1)
    assert store.acquire("a", "fp-a").status == "acquired"
    store.complete("a", 1)
    assert store.acquire("b", "fp-b").status == "acquired"  # evicts completed "a"
    assert store.acquire("a", "fp-a").status == "acquired"  # "b" is in flight: soft bound exceeded
    store.complete("a", 2)
    store.complete("b", 3)
    assert store.acquire("b", "fp-b").status == "replay"
    # "a" was the least recently used completed record and is evicted first
    assert store.acquire("c", "fp-c").status == "acquired"  # evicts both completed records
    assert store.acquire("b", "fp-b").status == "acquired"  # "b" was evicted


def test_in_progress_key_blocks_execution_in_runtime() -> None:
    calls = []
    store = InMemoryIdempotencyStore()
    args = {"amount": 1, "idempotency_key": "busy"}
    fingerprint = fingerprint_call("pay", args, exclude=("idempotency_key",))
    assert store.acquire("busy", fingerprint).status == "acquired"  # another worker is mid-call

    agent = _agent(
        [_pay_tool(calls)],
        [CallTool("pay", dict(args)), Finish("done")],
        policy=Policy(approval_at_or_above=None),
        idempotency_store=store,
    )
    result = agent.run("goal")
    observation = result.observations[0]
    assert observation.ok is False and observation.error_code == "idempotency_in_progress"
    assert calls == []
    event = next(e for e in result.trace if e["kind"] == "idempotency_conflict")
    assert event["reason"] == "in_progress"


def test_store_is_thread_safe_for_concurrent_acquires() -> None:
    store = InMemoryIdempotencyStore()
    statuses = []
    barrier = threading.Barrier(8)

    def worker():
        barrier.wait()
        statuses.append(store.acquire("same-key", "fp").status)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert statuses.count("acquired") == 1
    assert statuses.count("in_progress") == 7


class RecordingStore(IdempotencyStore):
    """A minimal custom store: proves the interface is pluggable."""

    def __init__(self):
        self.records: dict[str, tuple[str, object]] = {}
        self.in_flight: set[str] = set()
        self.calls: list[str] = []

    def acquire(self, key, fingerprint):
        self.calls.append("acquire")
        if key in self.in_flight:
            return IdempotencyReservation("in_progress")
        if key in self.records:
            stored_fp, result = self.records[key]
            if stored_fp != fingerprint:
                return IdempotencyReservation("conflict")
            return IdempotencyReservation("replay", IdempotencyRecord(key, stored_fp, result))
        self.in_flight.add(key)
        return IdempotencyReservation("acquired")

    def complete(self, key, result):
        self.calls.append("complete")
        self.in_flight.discard(key)
        self.records[key] = (fingerprint_call("pay", {"amount": 8}, exclude=("idempotency_key",)), result)

    def release(self, key):
        self.calls.append("release")
        self.in_flight.discard(key)


def test_custom_store_implementation_is_used_by_the_runtime() -> None:
    calls = []
    store = RecordingStore()
    args = {"amount": 8, "idempotency_key": "custom"}
    agent = _agent(
        [_pay_tool(calls)],
        [CallTool("pay", dict(args)), CallTool("pay", dict(args)), Finish("done")],
        policy=Policy(approval_at_or_above=None),
        idempotency_store=store,
    )
    result = agent.run("goal")
    assert [o.replayed for o in result.observations] == [False, True]
    assert calls == [(8, "custom")]
    assert store.calls == ["acquire", "complete", "acquire"]


def test_agent_creates_a_default_in_memory_store() -> None:
    agent = _agent([], [])
    assert isinstance(agent.idempotency_store, InMemoryIdempotencyStore)
    async_agent = AsyncGuardedAgent(ToolRegistry(), ScriptedPlanner([]))
    assert isinstance(async_agent.idempotency_store, InMemoryIdempotencyStore)


# ------------------------------------------------------------------ async path
def test_async_runtime_replays_conflicts_and_releases() -> None:
    calls = []

    async def ship(order_id, idempotency_key):
        calls.append((order_id, idempotency_key))
        if len(calls) < 3:
            raise TransientToolError("temporary")
        return {"shipped": order_id}

    tool = Tool(
        "ship",
        ship,
        risk=RiskLevel.SIDE_EFFECT,
        required=("order_id",),
        retryable=True,
        idempotency_key_param="idempotency_key",
    )

    async def scenario():
        agent = AsyncGuardedAgent(
            ToolRegistry([tool]),
            ScriptedPlanner(
                [
                    CallTool("ship", {"order_id": "o1", "idempotency_key": "k1"}),
                    CallTool("ship", {"order_id": "o1", "idempotency_key": "k1"}),
                    CallTool("ship", {"order_id": "o2", "idempotency_key": "k1"}),
                    Finish("done"),
                ]
            ),
            policy=Policy(max_retries=1, approval_at_or_above=None),
        )
        return await agent.run("goal")

    result = asyncio.run(scenario())
    failed, executed, conflict = result.observations
    assert failed.ok is False and failed.error_code == "retries_exhausted" and failed.attempts == 2
    # retry reused the same key, then failed; the key was released so the next
    # planner action executed once more and stored a result; the conflict did not execute
    assert executed.ok is True and executed.replayed is False
    assert conflict.error_code == "idempotency_conflict"
    assert calls == [("o1", "k1"), ("o1", "k1"), ("o1", "k1")]


def test_async_runtime_duplicate_call_replays_and_timeout_releases() -> None:
    calls = []

    async def slow_ship(order_id, idempotency_key):
        calls.append(idempotency_key)
        if len(calls) == 1:
            await asyncio.sleep(10)
        return "ok"

    tool = Tool(
        "slow_ship",
        slow_ship,
        risk=RiskLevel.SIDE_EFFECT,
        required=("order_id",),
        timeout_s=0.03,
        retryable=True,
        idempotency_key_param="idempotency_key",
    )

    async def scenario():
        agent = AsyncGuardedAgent(
            ToolRegistry([tool]),
            ScriptedPlanner(
                [
                    CallTool("slow_ship", {"order_id": "o1", "idempotency_key": "k"}),
                    CallTool("slow_ship", {"order_id": "o1", "idempotency_key": "k"}),
                    CallTool("slow_ship", {"order_id": "o1", "idempotency_key": "k"}),
                    Finish("done"),
                ]
            ),
            policy=Policy(max_retries=2, approval_at_or_above=None),
        )
        return await agent.run("goal")

    result = asyncio.run(scenario())
    timed_out, succeeded, replayed = result.observations
    assert timed_out.error_code == "tool_timeout" and timed_out.attempts == 1
    assert succeeded.ok is True and succeeded.replayed is False
    assert replayed.ok is True and replayed.replayed is True
    assert calls == ["k", "k"]  # timeout released, second call ran, third replayed
    assert result.usage["tool_calls"] == 2
