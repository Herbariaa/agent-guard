"""Reference planner adapters.

The runtime only requires a callable ``planner(state, tools) -> Action``.  The
JSON planner below adapts any chat model exposing ``generate(system=, user=)``.
"""

from __future__ import annotations

import json
from typing import Any

from .registry import ToolInfo
from .types import Action, AgentState, CallTool, Finish, PlannerError

SYSTEM_PROMPT = (
    "You are a careful research agent. Reply with a single JSON object and nothing else. "
    'To call a tool: {"action":"tool","tool":"<name>","args":{...}}. '
    'To finish: {"action":"finish","answer":"<answer>"}. '
    "Only call the listed tools. Base every factual claim on tool observations and cite their ids. "
    "If a tool call is denied or fails, adapt or finish with what you can support."
)


def _extract_json(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise PlannerError("LLM response did not contain a JSON object")
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise PlannerError(f"LLM response was not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise PlannerError("LLM response JSON must be an object")
    return data


class JsonLLMPlanner:
    """Planner backed by a chat LLM; the model chooses tools or finishes."""

    def __init__(self, llm: Any) -> None:
        self.llm = llm

    @staticmethod
    def _tool_payload(tools: list[ToolInfo]) -> list[dict[str, Any]]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "risk": tool.risk.label,
                "required": list(tool.required),
                "optional": list(tool.optional),
            }
            for tool in tools
        ]

    def __call__(self, state: AgentState, tools: list[ToolInfo]) -> Action:
        payload = {
            "goal": state.goal,
            "tools": self._tool_payload(tools),
            "observations": [obs.to_dict() for obs in state.observations],
            "instruction": "Choose the next tool call or finish. Reply with JSON only.",
        }
        raw = self.llm.generate(
            system=SYSTEM_PROMPT,
            user=json.dumps(payload, ensure_ascii=False, default=str),
        )
        data = _extract_json(raw)
        action = data.get("action")
        if action == "finish":
            answer = data.get("answer")
            if not isinstance(answer, str) or not answer.strip():
                raise PlannerError("finish action needs a non-empty 'answer'")
            return Finish(answer=answer)
        if action == "tool":
            name = data.get("tool")
            args = data.get("args", {})
            if not isinstance(name, str) or not name:
                raise PlannerError("tool action needs a non-empty 'tool'")
            if not isinstance(args, dict):
                raise PlannerError("tool action 'args' must be an object")
            return CallTool(name=name, args=args)
        raise PlannerError(f"unknown planner action: {action!r}")
