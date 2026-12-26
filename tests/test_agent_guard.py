from __future__ import annotations

import json

import pytest

from agent_guard import (
    ApprovalRequest,
    Budget,
    CallTool,
    Finish,
    GuardedAgent,
    Policy,
    RiskLevel,
    Tool,
    ToolError,
    ToolRegistry,
    TraceRecorder,
    TransientToolError,
    redact,
)
from agent_guard.policy import BudgetExceeded


class ScriptedPlanner:
    """Replays a fixed list of actions; records what it was shown."""

    def __init__(self, actions):
        self.actions = list(actions)
        self.seen_observations = []

    def __call__(self, state, tools):
        self.seen_observations.append(len(state.observations))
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
    registry = ToolRegistry(tools)
    planner = ScriptedPlanner(actions)
    return GuardedAgent(registry, planner, **kwargs), planner


# ------------------------------------------------------------------ registry
def test_registry_validates_names_duplicates_and_args() -> None:
    calls = []
    tool = Tool("echo", lambda text: calls.append(text) or text, required=("text",), optional=("times",))
    registry = ToolRegistry([tool])
    with pytest.raises(ValueError):
        registry.register(tool)
    with pytest.raises(ValueError):
        Tool("Bad Name", lambda: None)
    with pytest.raises(ValueError):
        tool.validate({})
    with pytest.raises(ValueError):
        tool.validate({"text": "x", "extra": 1})
    with pytest.raises(ValueError):
        tool.validate("not a dict")
    assert tool.invoke({"text": "hi"}) == "hi"
    assert calls == ["hi"]


def test_retryable_defaults_follow_risk() -> None:
    assert Tool("read_x", lambda: None).retryable is True
    assert Tool("write_x", lambda: None, risk=RiskLevel.SIDE_EFFECT).retryable is False
    assert Tool("write_y", lambda: None, risk=RiskLevel.SIDE_EFFECT, retryable=True).retryable is True


# ------------------------------------------------------------- policy guards
def test_unknown_tool_is_rejected_but_planner_can_continue() -> None:
    agent, planner = _agent([], [CallTool("ghost", {}), Finish("recovered")])
    result = agent.run("goal")
    assert result.status == "completed" and result.answer == "recovered"
    assert result.observations[0].ok is False
    assert result.observations[0].error_code == "unknown_tool"
    kinds = [e["kind"] for e in result.trace]
    assert "planner_error" not in kinds
    assert kinds[-1] == "run_finished"


def test_allowlist_denylist_and_max_risk_block_execution() -> None:
    calls = []
    tools = [
        Tool("read_a", lambda: calls.append("read_a") or "a"),
        Tool("write_b", lambda: calls.append("write_b") or "b", risk=RiskLevel.SIDE_EFFECT),
        Tool("nuke_c", lambda: calls.append("nuke_c") or "c", risk=RiskLevel.IRREVERSIBLE),
    ]
    agent, _ = _agent(
        tools,
        [CallTool("read_a"), CallTool("write_b"), CallTool("nuke_c"), Finish("ok")],
        policy=Policy(allowed_tools=frozenset({"read_a", "write_b", "nuke_c"}), denied_tools=frozenset(), max_risk=RiskLevel.SIDE_EFFECT, approval_at_or_above=None),
    )
    result = agent.run("goal")
    assert [o.error_code for o in result.observations] == [None, None, "risk_exceeds_policy"]
    assert calls == ["read_a", "write_b"]
    assert result.status == "completed"

    calls.clear()
    agent2, _ = _agent(tools, [CallTool("read_a"), Finish("ok")], policy=Policy(allowed_tools=frozenset({"write_b"})))
    result2 = agent2.run("goal")
    assert result2.observations[0].error_code == "tool_not_allowed"
    assert calls == []

    calls.clear()
    agent3, _ = _agent(tools, [CallTool("write_b"), Finish("ok")], policy=Policy(denied_tools=frozenset({"write_b"})))
    assert agent3.run("goal").observations[0].error_code == "tool_not_allowed"
    assert calls == []


def test_invalid_arguments_are_rejected_before_execution() -> None:
    calls = []
    agent, _ = _agent(
        [Tool("echo", lambda text: calls.append(text) or text, required=("text",))],
        [CallTool("echo", {}), CallTool("echo", {"text": "ok"}), Finish("done")],
        policy=Policy(approval_at_or_above=None),
    )
    result = agent.run("goal")
    assert result.observations[0].error_code == "invalid_arguments"
    assert result.observations[1].ok is True
    assert calls == ["ok"]


def test_approval_fail_closed_without_handler_and_when_handler_denies_or_raises() -> None:
    calls = []
    tool = Tool("delete_all", lambda: calls.append("executed") or "deleted", risk=RiskLevel.IRREVERSIBLE)
    actions = [CallTool("delete_all"), Finish("done")]

    agent, _ = _agent([tool], actions, policy=Policy(approval_at_or_above=RiskLevel.IRREVERSIBLE))
    result = agent.run("goal")
    assert result.observations[0].error_code == "approval_denied"
    resolved = next(e for e in result.trace if e["kind"] == "approval_resolved")
    assert resolved["approved"] is False and resolved["reason"] == "approval_handler_missing"
    assert calls == []

    agent, _ = _agent([tool], actions, policy=Policy(approval_at_or_above=RiskLevel.IRREVERSIBLE), approval_handler=lambda request: False)
    assert agent.run("goal").observations[0].error_code == "approval_denied"
    assert calls == []

    def broken(request):
        raise RuntimeError("approver service down")

    agent, _ = _agent([tool], actions, policy=Policy(approval_at_or_above=RiskLevel.IRREVERSIBLE), approval_handler=broken)
    result = agent.run("goal")
    assert result.observations[0].error_code == "approval_denied"
    assert "approval_handler_error" in result.observations[0].error_message
    assert calls == []


def test_approval_granted_runs_once_and_records_request() -> None:
    calls = []
    requests: list[ApprovalRequest] = []
    tool = Tool("send", lambda body: calls.append(body) or "sent", risk=RiskLevel.SIDE_EFFECT, required=("body",))
    agent, _ = _agent(
        [tool],
        [CallTool("send", {"body": "hello"}), Finish("done")],
        policy=Policy(approval_at_or_above=RiskLevel.SIDE_EFFECT),
        approval_handler=lambda request: requests.append(request) or True,
    )
    result = agent.run("goal")
    assert result.observations[0].ok is True
    assert result.observations[0].approved is True
    assert calls == ["hello"]
    assert len(requests) == 1
    assert requests[0].tool == "send" and requests[0].risk == int(RiskLevel.SIDE_EFFECT)
    assert requests[0].args == {"body": "hello"}


def test_invalid_args_are_rejected_before_asking_for_approval() -> None:
    requests: list[ApprovalRequest] = []
    tool = Tool("send", lambda body: body, risk=RiskLevel.SIDE_EFFECT, required=("body",))
    agent, _ = _agent(
        [tool],
        [CallTool("send", {"body": "x", "unexpected": 1}), Finish("done")],
        policy=Policy(approval_at_or_above=RiskLevel.SIDE_EFFECT),
        approval_handler=lambda request: requests.append(request) or True,
    )
    result = agent.run("goal")
    assert result.observations[0].error_code == "invalid_arguments"
    assert requests == []


def test_approval_receives_redacted_args() -> None:
    captured: list[ApprovalRequest] = []
    calls = []
    tool = Tool("send", lambda body, api_key: calls.append(api_key) or "sent", risk=RiskLevel.SIDE_EFFECT, required=("body", "api_key"))
    agent, _ = _agent(
        [tool],
        [CallTool("send", {"body": "hello", "api_key": "demo-live-secret-value"}), Finish("done")],
        policy=Policy(approval_at_or_above=RiskLevel.SIDE_EFFECT),
        approval_handler=lambda request: captured.append(request) or True,
    )
    result = agent.run("goal")
    assert result.observations[0].ok is True
    assert captured[0].args["api_key"] == "***"
    assert captured[0].args["body"] == "hello"
    assert calls == ["demo-live-secret-value"]  # the tool itself gets the real value
    assert all("demo-live-secret-value" not in json.dumps(e, ensure_ascii=False, default=str) for e in result.trace)


# ------------------------------------------------------------------- retries
def test_transient_errors_retried_with_exponential_backoff() -> None:
    attempts = []
    sleeps = []

    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise TransientToolError("timeout")
        return "ok"

    tool = Tool("flaky", flaky)
    agent, _ = _agent([tool], [CallTool("flaky"), Finish("done")], policy=Policy(max_retries=2, retry_backoff_s=0.5, approval_at_or_above=None), sleeper=sleeps.append)
    result = agent.run("goal")
    assert result.observations[0].ok is True
    assert result.observations[0].attempts == 3
    assert len(attempts) == 3
    assert sleeps == [0.5, 1.0]
    assert result.usage["tool_calls"] == 3
    assert sum(1 for e in result.trace if e["kind"] == "tool_error") == 2


def test_retries_exhausted_and_non_retryable_errors() -> None:
    def always_transient():
        raise TransientToolError("still down")

    agent, _ = _agent([Tool("flaky", always_transient)], [CallTool("flaky"), Finish("done")], policy=Policy(max_retries=2))
    result = agent.run("goal")
    assert result.observations[0].error_code == "retries_exhausted"
    assert result.observations[0].attempts == 3

    calls = []

    def bad():
        calls.append(1)
        raise ToolError("invalid input for good")

    agent, _ = _agent([Tool("bad", bad)], [CallTool("bad"), Finish("done")], policy=Policy(max_retries=3))
    result = agent.run("goal")
    assert result.observations[0].error_code == "tool_error"
    assert result.observations[0].attempts == 1 and len(calls) == 1

    def crashes():
        calls.append(1)
        raise ZeroDivisionError("bug")

    agent, _ = _agent([Tool("crash", crashes)], [CallTool("crash"), Finish("done")], policy=Policy(max_retries=3))
    result = agent.run("goal")
    assert result.observations[0].error_code == "tool_exception"
    assert result.observations[0].attempts == 1


def test_side_effect_tool_is_not_retried_even_on_transient_error() -> None:
    calls = []

    def write():
        calls.append(1)
        raise TransientToolError("ambiguous write outcome")

    agent, _ = _agent(
        [Tool("write", write, risk=RiskLevel.SIDE_EFFECT)],
        [CallTool("write"), Finish("done")],
        policy=Policy(max_retries=3, approval_at_or_above=None),
    )
    result = agent.run("goal")
    assert result.observations[0].error_code == "tool_error"
    assert len(calls) == 1


# -------------------------------------------------------------------- budget
def test_max_steps_exhausted_ends_run() -> None:
    agent, _ = _agent([], [CallTool("ghost"), CallTool("ghost"), CallTool("ghost")], budget=Budget(max_steps=2, max_tool_calls=10))
    result = agent.run("goal")
    assert result.status == "budget_exhausted"
    assert result.usage["steps"] == 2
    assert result.trace[-2]["kind"] == "budget_exhausted"
    assert result.trace[-2]["resource"] == "max_steps"
    assert result.trace[-1]["kind"] == "run_finished"


def test_max_tool_calls_counts_retry_attempts() -> None:
    def flaky():
        raise TransientToolError("timeout")

    agent, _ = _agent(
        [Tool("flaky", flaky)],
        [CallTool("flaky"), Finish("done")],
        policy=Policy(max_retries=5),
        budget=Budget(max_steps=5, max_tool_calls=2),
    )
    result = agent.run("goal")
    assert result.status == "budget_exhausted"
    assert result.usage["tool_calls"] == 2
    assert result.observations == []  # the action never completed
    assert any(e["kind"] == "budget_exhausted" and e["resource"] == "max_tool_calls" for e in result.trace)


def test_wall_clock_budget_exhausted() -> None:
    clock = FakeClock()
    budget = Budget(max_steps=5, max_tool_calls=5, max_seconds=10.0, started_at=clock.now)

    def slow():
        clock.advance(11.0)
        return "late"

    agent, _ = _agent([Tool("slow", slow)], [CallTool("slow"), Finish("done")], budget=budget, clock=clock)
    result = agent.run("goal")
    assert result.status == "budget_exhausted"
    assert any(e["kind"] == "budget_exhausted" and e["resource"] == "max_seconds" for e in result.trace)


def test_budget_token_and_positive_limit_validation() -> None:
    budget = Budget(max_tokens=10)
    budget.charge_tokens(4)
    with pytest.raises(BudgetExceeded):
        budget.charge_tokens(7)
    assert budget.tokens == 4
    with pytest.raises(ValueError):
        Budget(max_steps=0)
    with pytest.raises(ValueError):
        Policy(max_retries=-1)


# --------------------------------------------------------------- trace/redact
def test_redact_masks_secrets_and_truncates() -> None:
    payload = {
        "api_key": "sk-abc",
        "Authorization": "Bearer abc.def",
        "user": {"password": "p", "name": "杜成林"},
        "items": ["token=xyz", "x" * 600],
        "message": "Authorization: Bearer topsecret123",
    }
    cleaned = redact(payload)
    assert cleaned["api_key"] == "***"
    assert cleaned["Authorization"] == "***"
    assert cleaned["user"]["password"] == "***"
    assert cleaned["user"]["name"] == "杜成林"
    assert cleaned["message"] == "Authorization: Bearer ***"
    assert "topsecret123" not in json.dumps(cleaned, ensure_ascii=False)
    assert "truncated" not in cleaned["items"][1] and cleaned["items"][1].endswith("chars)")
    assert len(cleaned["items"][1]) < 600


def test_trace_recorder_exports_jsonl(tmp_path) -> None:
    recorder = TraceRecorder(run_id="run-1")
    recorder.record("run_started", goal="g")
    recorder.record("tool_result", ok=True, result={"n": 1})
    path = recorder.write_jsonl(tmp_path / "nested" / "trace.jsonl")
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [line["seq"] for line in lines] == [1, 2]
    assert lines[0]["run_id"] == "run-1" and lines[1]["kind"] == "tool_result"
    assert {"seq", "ts", "run_id", "kind"} <= set(lines[0])


# -------------------------------------------------------------- planner errors
def test_planner_exception_becomes_planner_error_result() -> None:
    def broken_planner(state, tools):
        raise RuntimeError("model exploded")

    agent = GuardedAgent(ToolRegistry(), broken_planner)
    result = agent.run("goal")
    assert result.status == "planner_error"
    assert result.answer is None
    assert "model exploded" in (result.error or "")
    assert any(e["kind"] == "planner_error" for e in result.trace)


def test_planner_returning_garbage_is_reported() -> None:
    agent = GuardedAgent(ToolRegistry(), lambda state, tools: {"action": "think"})
    result = agent.run("goal")
    assert result.status == "planner_error"
    assert "unsupported action" in (result.error or "")
