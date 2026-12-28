from __future__ import annotations

import asyncio
import threading
import time

import pytest

from agent_guard import (
    ApprovalRequest,
    AsyncGuardedAgent,
    CallTool,
    Finish,
    Policy,
    RiskLevel,
    Tool,
    ToolRegistry,
    TransientToolError,
)


class ScriptedPlanner:
    def __init__(self, actions):
        self.actions = list(actions)

    def __call__(self, state, tools):
        if not self.actions:
            return Finish(answer="done")
        return self.actions.pop(0)


def _agent(tools, actions, **kwargs):
    return AsyncGuardedAgent(ToolRegistry(tools), ScriptedPlanner(actions), **kwargs)


def _run(coro):
    return asyncio.run(coro)


def test_async_and_sync_tools_run_in_order_in_async_runtime() -> None:
    async def async_add(a, b):
        await asyncio.sleep(0)
        return a + b

    def sync_mul(a, b):
        return a * b

    agent = _agent(
        [
            Tool("async_add", async_add, required=("a", "b")),
            Tool("sync_mul", sync_mul, required=("a", "b")),
        ],
        [CallTool("async_add", {"a": 2, "b": 3}), CallTool("sync_mul", {"a": 4, "b": 5}), Finish("ok")],
        policy=Policy(approval_at_or_above=None),
    )
    result = _run(agent.run("goal"))
    assert result.status == "completed"
    assert [o.ok for o in result.observations] == [True, True]
    assert [o.result for o in result.observations] == [5, 20]
    assert result.usage["tool_calls"] == 2
    kinds = [event["kind"] for event in result.trace]
    assert kinds.count("tool_result") == 2
    assert kinds[-1] == "run_finished"


def test_async_tool_timeout_cancels_task_and_runs_cleanup() -> None:
    events: list[str] = []

    async def slow_tool():
        try:
            await asyncio.sleep(10)
        finally:
            events.append("cleanup")

    async def scenario():
        agent = _agent(
            [Tool("slow_tool", slow_tool, timeout_s=0.05)],
            [CallTool("slow_tool"), Finish("recovered")],
            tool_timeout_s=5.0,
        )
        started = time.monotonic()
        result = await agent.run("goal")
        elapsed = time.monotonic() - started
        leftover = [
            task
            for task in asyncio.all_tasks()
            if task is not asyncio.current_task() and not task.done()
        ]
        return result, elapsed, leftover

    result, elapsed, leftover = _run(scenario())
    assert result.status == "completed" and result.answer == "recovered"
    observation = result.observations[0]
    assert observation.ok is False
    assert observation.error_code == "tool_timeout"
    assert observation.attempts == 1
    assert "0.05" in observation.error_message
    assert elapsed < 1.0
    assert events == ["cleanup"]
    assert leftover == []
    timeout_events = [event for event in result.trace if event["kind"] == "tool_timeout"]
    assert len(timeout_events) == 1
    assert timeout_events[0]["timeout_s"] == 0.05
    assert timeout_events[0]["retryable"] is False


def test_timeout_is_not_retried_even_for_retryable_read_tool() -> None:
    calls = 0

    async def slow_read():
        nonlocal calls
        calls += 1
        await asyncio.sleep(10)

    agent = _agent(
        [Tool("slow_read", slow_read, timeout_s=0.03)],
        [CallTool("slow_read"), Finish("done")],
        policy=Policy(approval_at_or_above=None, max_retries=3, retry_backoff_s=0.01),
    )
    result = _run(agent.run("goal"))
    assert calls == 1
    assert result.observations[0].error_code == "tool_timeout"
    assert result.observations[0].attempts == 1
    assert result.usage["tool_calls"] == 1


def test_blocking_sync_tool_returns_control_promptly() -> None:
    release = threading.Event()
    finished = threading.Event()

    def blocking_tool():
        release.wait(2.0)
        finished.set()
        return "late"

    agent = _agent(
        [Tool("blocking_tool", blocking_tool, timeout_s=0.05)],
        [CallTool("blocking_tool"), Finish("run continues")],
    )
    started = time.monotonic()
    result = _run(agent.run("goal"))
    elapsed = time.monotonic() - started

    assert result.status == "completed" and result.answer == "run continues"
    assert result.observations[0].error_code == "tool_timeout"
    assert result.observations[0].attempts == 1
    assert elapsed < 0.5
    # The worker thread is daemon-only: the run did not wait for it, but the tool can still finish.
    release.set()
    assert finished.wait(1.0)


def test_per_tool_timeout_overrides_agent_default() -> None:
    async def slow_tool():
        await asyncio.sleep(10)

    def quick_tool():
        return "quick"

    agent = _agent(
        [
            Tool("slow_tool", slow_tool, timeout_s=0.03),
            Tool("quick_tool", quick_tool, timeout_s=2.0),
        ],
        [CallTool("slow_tool"), CallTool("quick_tool"), Finish("done")],
        tool_timeout_s=5.0,
    )
    result = _run(agent.run("goal"))
    assert result.observations[0].error_code == "tool_timeout"
    assert result.observations[1].ok is True and result.observations[1].result == "quick"


def test_agent_default_timeout_applies_when_tool_has_none() -> None:
    def blocking_tool():
        time.sleep(0.5)
        return "late"

    agent = _agent(
        [Tool("blocking_tool", blocking_tool)],
        [CallTool("blocking_tool"), Finish("done")],
        tool_timeout_s=0.03,
    )
    started = time.monotonic()
    result = _run(agent.run("goal"))
    assert time.monotonic() - started < 0.4
    assert result.observations[0].error_code == "tool_timeout"


def test_transient_errors_are_retried_with_async_backoff() -> None:
    attempts = 0

    async def flaky():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise TransientToolError("503")
        return "ok"

    delays: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)

    agent = _agent(
        [Tool("flaky", flaky, timeout_s=1.0)],
        [CallTool("flaky"), Finish("done")],
        policy=Policy(approval_at_or_above=None, max_retries=2, retry_backoff_s=0.25),
        sleeper=fake_sleep,
    )
    result = _run(agent.run("goal"))
    observation = result.observations[0]
    assert observation.ok is True and observation.attempts == 3 and observation.result == "ok"
    assert delays == [0.25, 0.5]


def test_async_approval_handler_is_supported_and_fails_closed() -> None:
    calls: list[str] = []

    def send_mail():
        calls.append("sent")
        return "message-id"

    tool = Tool("send_mail", send_mail, risk=RiskLevel.SIDE_EFFECT)

    async def approve(request: ApprovalRequest) -> bool:
        await asyncio.sleep(0)
        assert request.tool == "send_mail"
        return True

    async def explode(request: ApprovalRequest) -> bool:
        raise RuntimeError("approver offline")

    approved_agent = _agent(
        [tool],
        [CallTool("send_mail"), Finish("done")],
        approval_handler=approve,
    )
    approved = _run(approved_agent.run("goal"))
    assert approved.observations[0].ok is True
    assert calls == ["sent"]

    calls.clear()
    denied_agent = _agent(
        [tool],
        [CallTool("send_mail"), Finish("done")],
        approval_handler=explode,
    )
    denied = _run(denied_agent.run("goal"))
    assert denied.observations[0].error_code == "approval_denied"
    assert "approver offline" in denied.observations[0].error_message
    assert calls == []


def test_async_planner_is_supported_and_policy_rejections_still_apply() -> None:
    async def planner(state, tools):
        await asyncio.sleep(0)
        if not state.observations:
            return CallTool("ghost")
        return Finish("recovered")

    agent = AsyncGuardedAgent(ToolRegistry([]), planner)
    result = _run(agent.run("goal"))
    assert result.status == "completed" and result.answer == "recovered"
    assert result.observations[0].error_code == "unknown_tool"


def test_timeout_validation() -> None:
    with pytest.raises(ValueError):
        Tool("bad_timeout", lambda: None, timeout_s=0)
    with pytest.raises(ValueError):
        Tool("bad_timeout", lambda: None, timeout_s=-1)
    with pytest.raises(ValueError):
        _agent([], [], tool_timeout_s=0)
    with pytest.raises(ValueError):
        _agent([], [], cleanup_grace_s=-0.1)
    assert Tool("ok_timeout", lambda: None, timeout_s=1.5).info().timeout_s == 1.5
    assert Tool("default_timeout", lambda: None).info().timeout_s is None
