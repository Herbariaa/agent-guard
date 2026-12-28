"""Offline LangGraph example: guarded tool calls with interrupt-based human approval.

Run with::

    pip install -e ".[langgraph]"
    python examples/langgraph_approval_demo.py

No LLM or API key is needed: the planner is deterministic, the checkpointer is
in-memory and the outbox is a Python list.

The graph has two nodes:

``approval_gate``
    Wraps the approval step.  When the requested tool's risk level requires
    human approval, it calls LangGraph's ``interrupt(prompt)`` and pauses the
    graph.  Resuming with ``Command(resume={"approved": True/False})`` (or a
    plain bool) re-runs the node and returns the decision.

``guarded_call``
    Wraps :class:`GuardedAgent`.  A one-action planner hands the requested call
    to the agent; the agent applies registry lookup, policy, validation,
    idempotency, approval and budget checks exactly as it does outside a graph.
    The resumed decision is passed to the agent as its ``approval_handler`` so
    a denial is recorded by agent-guard itself (``approval_denied``).

The approval pause lives in the graph node, not inside ``GuardedAgent``'s
approval callback: the agent treats an exception from an approval handler as a
denial (fail closed), which would swallow LangGraph's ``GraphInterrupt``.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from agent_guard import (
    Budget,
    CallTool,
    Finish,
    GuardedAgent,
    IdempotencyStore,
    InMemoryIdempotencyStore,
    Policy,
    RiskLevel,
    Tool,
    ToolRegistry,
    TraceRecorder,
    redact,
)


class MemoState(TypedDict, total=False):
    """Graph state shared by the LangGraph nodes."""

    goal: str
    action: dict[str, Any] | None  # {"tool": name, "args": {...}}
    decision: bool | None
    status: str
    answer: str | None
    observations: list[dict[str, Any]]
    trace: list[dict[str, Any]]


def parse_decision(value: Any) -> bool:
    """Interpret a resume value; anything unrecognised is a denial (fail closed)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, dict):
        return value.get("approved") is True
    return False


def make_registry(outbox: list[dict[str, Any]] | None = None) -> ToolRegistry:
    """Register the demo's write tool; every real send appends to ``outbox``."""
    sent = outbox if outbox is not None else []

    def send_memo(
        recipient: str, subject: str, body: str, idempotency_key: str
    ) -> dict[str, Any]:
        message_id = f"MSG-{len(sent) + 1:03d}"
        sent.append(
            {
                "message_id": message_id,
                "recipient": recipient,
                "subject": subject,
                "body": body,
                "idempotency_key": idempotency_key,
            }
        )
        return {"message_id": message_id, "recipient": recipient, "subject": subject}

    return ToolRegistry(
        [
            Tool(
                "send_memo",
                send_memo,
                description="Send an investment memo to a recipient",
                risk=RiskLevel.SIDE_EFFECT,
                required=("recipient", "subject", "body"),
                # Explicit opt-in to retries: writes are not retried by default.
                retryable=True,
                idempotency_key_param="idempotency_key",
            )
        ]
    )


def build_memo_graph(
    registry: ToolRegistry,
    *,
    policy: Policy | None = None,
    idempotency_store: IdempotencyStore | None = None,
    checkpointer: Any = None,
) -> Any:
    """Compile the approval → guarded tool call graph.

    Pass the same ``idempotency_store`` to several compiled graphs (or share
    one store across processes) to make a repeated call with the same key a
    replay instead of a second side effect.  ``checkpointer`` defaults to a
    fresh ``InMemorySaver``; use a persistent checkpointer to resume across
    processes.
    """
    policy = policy or Policy(approval_at_or_above=RiskLevel.SIDE_EFFECT, max_retries=2)
    store: IdempotencyStore = (
        idempotency_store if idempotency_store is not None else InMemoryIdempotencyStore()
    )

    def approval_gate(state: MemoState) -> dict[str, Any]:
        action = state.get("action") or {}
        name = action.get("tool", "")
        args = action.get("args") or {}
        tool = registry.get(name)
        if (
            tool is None
            or policy.approval_at_or_above is None
            or not policy.requires_approval(tool.risk)
        ):
            return {"decision": None}
        prompt = {
            "type": "approval_request",
            "goal": state.get("goal", ""),
            "tool": name,
            "description": tool.description,
            "risk": tool.risk.label,
            "args": redact(args),
        }
        resumed = interrupt(prompt)
        return {"decision": parse_decision(resumed)}

    def guarded_call(state: MemoState) -> dict[str, Any]:
        action = state.get("action") or {}
        name = action.get("tool", "")
        args = action.get("args") or {}
        decision = state.get("decision")
        goal = state.get("goal", "")
        actions = [CallTool(name, args)]

        def one_action_planner(agent_state, tools):
            if actions:
                return actions.pop(0)
            last = agent_state.observations[-1] if agent_state.observations else None
            if last is not None and last.ok:
                return Finish(json.dumps(last.result, ensure_ascii=False, default=str))
            return Finish("tool call was not completed")

        agent = GuardedAgent(
            registry,
            one_action_planner,
            policy=policy,
            budget=Budget(max_steps=3, max_tool_calls=3, max_seconds=30.0),
            # The human decision came from interrupt() in approval_gate.  When
            # no approval is required the handler is never called.
            approval_handler=(None if decision is None else (lambda request: decision)),
            trace=TraceRecorder(),
            idempotency_store=store,
        )
        result = agent.run(goal or name)
        return {
            "status": result.status,
            "answer": result.answer,
            "observations": [asdict(observation) for observation in result.observations],
            "trace": result.trace,
        }

    builder = StateGraph(MemoState)
    builder.add_node("approval_gate", approval_gate)
    builder.add_node("guarded_call", guarded_call)
    builder.add_edge(START, "approval_gate")
    builder.add_edge("approval_gate", "guarded_call")
    builder.add_edge("guarded_call", END)
    return builder.compile(checkpointer=checkpointer or InMemorySaver())


def demo_action() -> dict[str, Any]:
    return {
        "tool": "send_memo",
        "args": {
            "recipient": "ic@example.com",
            "subject": "星河精密尽调备忘录",
            "body": "客户集中度偏高，建议补充核查。",
            # A stable business key: retries and duplicate graph runs reuse it.
            "idempotency_key": "memo-xinghe-2026-q4",
        },
    }


def _print_outcome(label: str, final: dict[str, Any], outbox: list[dict[str, Any]]) -> None:
    observation = final["observations"][0]
    print(f"[{label}] status={final['status']} answer={final['answer']}")
    print(
        "  observation: "
        f"ok={observation['ok']} error_code={observation['error_code']} "
        f"attempts={observation['attempts']} replayed={observation['replayed']} "
        f"approved={observation['approved']}"
    )
    print(f"  outbox size: {len(outbox)}")


def main() -> None:
    outbox: list[dict[str, Any]] = []
    registry = make_registry(outbox)
    # One shared store across graph runs is what turns a duplicate send into a replay.
    store = InMemoryIdempotencyStore()
    graph = build_memo_graph(registry, idempotency_store=store)
    initial = {"goal": "发送星河精密尽调备忘录", "action": demo_action()}

    # 1. Human denies: the graph pauses, then resumes and the tool is not executed.
    denied_thread = {"configurable": {"thread_id": "deny-existing"}}
    paused = graph.invoke(initial, denied_thread)
    print("[deny] graph paused at interrupt:")
    print("  " + json.dumps(paused["__interrupt__"][0].value, ensure_ascii=False))
    final = graph.invoke(Command(resume={"approved": False}), denied_thread)
    _print_outcome("deny", final, outbox)

    # 2. Human approves: resuming executes the tool once.
    approved_thread = {"configurable": {"thread_id": "approve-existing"}}
    paused = graph.invoke(initial, approved_thread)
    print("[approve] graph paused at interrupt:")
    print("  " + json.dumps(paused["__interrupt__"][0].value, ensure_ascii=False))
    final = graph.invoke(Command(resume={"approved": True}), approved_thread)
    _print_outcome("approve", final, outbox)
    kinds = [event["kind"] for event in final["trace"]]
    print("  trace kinds: " + " → ".join(kinds))

    # 3. The same business key arrives again in a new thread: answered by the
    #    idempotency store, the outbox still holds exactly one message.
    duplicate_thread = {"configurable": {"thread_id": "retry-existing"}}
    graph.invoke(initial, duplicate_thread)
    final = graph.invoke(Command(resume=True), duplicate_thread)
    _print_outcome("duplicate-key", final, outbox)
    assert len(outbox) == 1, "the idempotency store must prevent a second send"
    print(f"final outbox: {len(outbox)} message(s); idempotency key replayed without sending again")


if __name__ == "__main__":
    main()
