"""Tests for the offline LangGraph node wrapper example.

Skipped when the optional ``langgraph`` extra is not installed.
"""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("langgraph")

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.types import Command  # noqa: E402

from agent_guard import InMemoryIdempotencyStore, Policy, RiskLevel, Tool  # noqa: E402

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "langgraph_approval_demo.py"


def _load_example():
    spec = importlib.util.spec_from_file_location("langgraph_approval_demo", _EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # LangGraph resolves the state TypedDict's annotations through sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


demo = _load_example()


def _config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def _initial(action: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"goal": "发送星河精密尽调备忘录", "action": action or demo.demo_action()}


def _setup(**kwargs):
    outbox: list[dict[str, Any]] = []
    registry = demo.make_registry(outbox)
    graph = demo.build_memo_graph(
        registry, idempotency_store=kwargs.pop("store", InMemoryIdempotencyStore()), **kwargs
    )
    return graph, outbox


def test_write_tool_pauses_at_interrupt_with_redacted_approval_prompt():
    graph, outbox = _setup()
    paused = graph.invoke(_initial(), _config("pause"))
    assert len(paused["__interrupt__"]) == 1
    prompt = paused["__interrupt__"][0].value
    assert prompt["type"] == "approval_request"
    assert prompt["tool"] == "send_memo"
    assert prompt["risk"] == "side_effect"
    assert prompt["args"]["idempotency_key"] == "memo-xinghe-2026-q4"
    # Nothing has executed while the graph waits for the human.
    assert outbox == []


def test_resume_with_denial_records_approval_denied_and_does_not_execute():
    graph, outbox = _setup()
    config = _config("deny")
    graph.invoke(_initial(), config)
    final = graph.invoke(Command(resume={"approved": False}), config)
    observation = final["observations"][0]
    assert observation["ok"] is False
    assert observation["error_code"] == "approval_denied"
    assert observation["approved"] is False
    assert observation["attempts"] == 0
    assert outbox == []
    kinds = [event["kind"] for event in final["trace"]]
    assert "approval_requested" in kinds and "approval_resolved" in kinds
    assert kinds[-1] == "run_finished"


def test_resume_with_approval_executes_tool_once_and_returns_its_result():
    graph, outbox = _setup()
    config = _config("approve")
    graph.invoke(_initial(), config)
    final = graph.invoke(Command(resume={"approved": True}), config)
    observation = final["observations"][0]
    assert final["status"] == "completed"
    assert observation["ok"] is True
    assert observation["approved"] is True
    assert observation["attempts"] == 1
    assert observation["replayed"] is False
    assert observation["result"]["message_id"] == "MSG-001"
    assert len(outbox) == 1
    assert final["answer"] == (
        '{"message_id": "MSG-001", "recipient": "ic@example.com", '
        '"subject": "星河精密尽调备忘录"}'
    )
    kinds = [event["kind"] for event in final["trace"]]
    assert kinds.index("idempotency_acquired") < kinds.index("tool_attempt")
    assert kinds.index("idempotency_stored") < kinds.index("tool_result")


def test_plain_bool_resume_value_is_accepted():
    graph, outbox = _setup()
    config = _config("bool-resume")
    graph.invoke(_initial(), config)
    final = graph.invoke(Command(resume=True), config)
    assert final["observations"][0]["approved"] is True
    assert len(outbox) == 1


def test_repeated_business_key_on_a_new_thread_replays_without_second_send():
    graph, outbox = _setup()
    first = _config("first")
    graph.invoke(_initial(), first)
    graph.invoke(Command(resume={"approved": True}), first)

    second = _config("second")
    graph.invoke(_initial(), second)
    final = graph.invoke(Command(resume={"approved": True}), second)
    observation = final["observations"][0]
    assert observation["ok"] is True
    assert observation["replayed"] is True
    assert observation["attempts"] == 0
    assert observation["result"]["message_id"] == "MSG-001"
    assert len(outbox) == 1
    assert "idempotency_replay" in [event["kind"] for event in final["trace"]]


def test_same_key_with_different_arguments_conflicts_instead_of_sending_again():
    graph, outbox = _setup()
    first = _config("first")
    graph.invoke(_initial(), first)
    graph.invoke(Command(resume={"approved": True}), first)

    changed = copy.deepcopy(demo.demo_action())
    changed["args"]["body"] = "改过的内容"
    second = _config("changed")
    graph.invoke(_initial(changed), second)
    final = graph.invoke(Command(resume={"approved": True}), second)
    observation = final["observations"][0]
    assert observation["ok"] is False
    assert observation["error_code"] == "idempotency_conflict"
    assert observation["attempts"] == 0
    assert len(outbox) == 1
    assert outbox[0]["body"] == "客户集中度偏高，建议补充核查。"


def test_read_only_tools_skip_the_approval_interrupt():
    def lookup(symbol: str) -> dict[str, str]:
        return {"symbol": symbol, "price": "42.00"}

    registry = demo.make_registry([])
    registry.register(
        Tool("lookup_price", lookup, risk=RiskLevel.READ_ONLY, required=("symbol",))
    )
    graph = demo.build_memo_graph(registry)
    final = graph.invoke(
        {
            "goal": "查询股价",
            "action": {"tool": "lookup_price", "args": {"symbol": "600001"}},
        },
        _config("read-only"),
    )
    assert "__interrupt__" not in final
    observation = final["observations"][0]
    assert observation["ok"] is True
    assert observation["approved"] is None
    assert observation["result"]["price"] == "42.00"


def test_policy_without_approval_threshold_never_interrupts():
    graph, outbox = _setup(policy=Policy(approval_at_or_above=None, max_retries=2))
    final = graph.invoke(_initial(), _config("no-approval-policy"))
    assert "__interrupt__" not in final
    assert final["observations"][0]["ok"] is True
    assert len(outbox) == 1


@pytest.mark.parametrize(
    "value", [None, 0, 1, "yes", [], {}, {"approved": "true"}, {"approved": False}]
)
def test_unrecognised_resume_values_fail_closed_as_denial(value):
    assert demo.parse_decision(value) is False


def test_interrupt_and_resume_across_separately_compiled_graphs():
    # The checkpointer and the idempotency store are the shared state; a
    # resumed run does not need the original Python process or graph object.
    outbox: list[dict[str, Any]] = []
    store = InMemoryIdempotencyStore()
    checkpointer = InMemorySaver()
    registry = demo.make_registry(outbox)

    first_graph = demo.build_memo_graph(
        registry, idempotency_store=store, checkpointer=checkpointer
    )
    paused = first_graph.invoke(_initial(), _config("cross-process"))
    assert "__interrupt__" in paused

    second_graph = demo.build_memo_graph(
        registry, idempotency_store=store, checkpointer=checkpointer
    )
    final = second_graph.invoke(Command(resume={"approved": True}), _config("cross-process"))
    assert final["observations"][0]["ok"] is True
    assert len(outbox) == 1
