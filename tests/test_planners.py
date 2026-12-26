from __future__ import annotations

import json

import pytest

from agent_guard import (
    AgentState,
    CallTool,
    Finish,
    GuardedAgent,
    JsonLLMPlanner,
    PlannerError,
    Tool,
    ToolRegistry,
)


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def generate(self, *, system: str, user: str) -> str:
        self.prompts.append({"system": system, "user": user})
        return self.replies.pop(0)


def test_json_planner_parses_tool_call_and_finish() -> None:
    llm = FakeLLM(
        [
            '{"action":"tool","tool":"echo","args":{"text":"hi"}}',
            "```json\n" + json.dumps({"action": "finish", "answer": "完成"}) + "\n```",
        ]
    )
    registry = ToolRegistry([Tool("echo", lambda text: text, required=("text",))])
    result = GuardedAgent(registry, JsonLLMPlanner(llm)).run("say hi")
    assert result.status == "completed"
    assert result.answer == "完成"
    assert result.observations[0].ok is True and result.observations[0].result == "hi"
    payload = json.loads(llm.prompts[0]["user"])
    assert payload["goal"] == "say hi"
    assert [tool["name"] for tool in payload["tools"]] == ["echo"]
    assert payload["tools"][0]["risk"] == "read_only"


@pytest.mark.parametrize(
    "reply",
    [
        "not json at all",
        '{"action":"think"}',
        '{"action":"tool","tool":"echo","args":[1,2]}',
        '{"action":"finish","answer":""}',
    ],
)
def test_json_planner_rejects_malformed_actions(reply: str) -> None:
    with pytest.raises(PlannerError):
        JsonLLMPlanner(FakeLLM([reply]))(state=AgentState(goal="g"), tools=[])


def test_malformed_llm_output_ends_run_as_planner_error() -> None:
    registry = ToolRegistry([Tool("echo", lambda text: text, required=("text",))])
    result = GuardedAgent(registry, JsonLLMPlanner(FakeLLM(["I refuse to answer in JSON"]))).run("g")
    assert result.status == "planner_error"
    assert "JSON" in (result.error or "")


def test_planner_action_vs_guardrail_denial() -> None:
    llm = FakeLLM(
        [
            '{"action":"tool","tool":"ghost","args":{}}',
            '{"action":"finish","answer":"工具不存在，已停止"}',
        ]
    )
    result = GuardedAgent(ToolRegistry(), JsonLLMPlanner(llm)).run("g")
    assert result.status == "completed"
    assert result.observations[0].error_code == "unknown_tool"
    assert result.answer == "工具不存在，已停止"
    second_payload = json.loads(llm.prompts[1]["user"])
    assert second_payload["observations"][0]["ok"] is False
    assert second_payload["observations"][0]["error_code"] == "unknown_tool"
