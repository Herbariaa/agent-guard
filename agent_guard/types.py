"""Core value objects for the guarded agent runtime."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import IntEnum
from typing import Any


class RiskLevel(IntEnum):
    """How much damage a tool call can do if it goes wrong."""

    READ_ONLY = 0
    SIDE_EFFECT = 1
    IRREVERSIBLE = 2

    @property
    def label(self) -> str:
        return {0: "read_only", 1: "side_effect", 2: "irreversible"}[int(self)]


@dataclass(frozen=True, slots=True)
class ToolOutcome:
    """Result of one guarded tool execution (including policy rejections)."""

    tool: str
    ok: bool
    result: Any = None
    error_code: str | None = None
    error_message: str = ""
    attempts: int = 0
    approved: bool | None = None
    duration_ms: float = 0.0
    replayed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CallTool:
    """Planner action: invoke a registered tool."""

    name: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Finish:
    """Planner action: end the run with a final answer."""

    answer: str


Action = CallTool | Finish


@dataclass(slots=True)
class Observation:
    """What the agent remembers after one tool action."""

    step: int
    tool: str
    args: dict[str, Any]
    ok: bool
    result: Any = None
    error_code: str | None = None
    error_message: str = ""
    attempts: int = 0
    approved: bool | None = None
    replayed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AgentState:
    """Mutable state passed to the planner on every step."""

    goal: str
    observations: list[Observation] = field(default_factory=list)
    scratch: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RunResult:
    status: str  # completed | budget_exhausted | planner_error
    answer: str | None
    observations: list[Observation]
    trace: list[dict[str, Any]]
    usage: dict[str, Any]
    error: str | None = None


class ToolError(Exception):
    """Base class for expected tool failures. Not retried by default."""

    retryable = False


class TransientToolError(ToolError):
    """A failure that may succeed on a later attempt (timeout, 503, ...)."""

    retryable = True


class BudgetExceeded(RuntimeError):
    """Raised when a run would exceed one of its hard limits."""

    def __init__(self, resource: str, limit: float) -> None:
        self.resource = resource
        self.limit = limit
        super().__init__(f"budget exceeded: {resource} (limit={limit})")


class PlannerError(RuntimeError):
    """The planner produced an action that cannot be parsed or executed."""
