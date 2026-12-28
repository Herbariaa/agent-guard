"""agent-guard: auditable guardrails (policy, approval, budget, retries) for tool-calling agents."""

from .async_runtime import AsyncGuardedAgent
from .idempotency import (
    IdempotencyRecord,
    IdempotencyReservation,
    IdempotencyStore,
    InMemoryIdempotencyStore,
)
from .planners import JsonLLMPlanner
from .policy import ApprovalRequest, Budget, Policy
from .registry import Tool, ToolInfo, ToolRegistry
from .runtime import GuardedAgent
from .trace import TraceRecorder, redact
from .types import (
    AgentState,
    BudgetExceeded,
    CallTool,
    Finish,
    Observation,
    PlannerError,
    RiskLevel,
    RunResult,
    ToolError,
    ToolOutcome,
    TransientToolError,
)

__all__ = [
    "AgentState",
    "ApprovalRequest",
    "AsyncGuardedAgent",
    "Budget",
    "BudgetExceeded",
    "CallTool",
    "Finish",
    "GuardedAgent",
    "IdempotencyRecord",
    "IdempotencyReservation",
    "IdempotencyStore",
    "InMemoryIdempotencyStore",
    "JsonLLMPlanner",
    "Observation",
    "PlannerError",
    "Policy",
    "RiskLevel",
    "RunResult",
    "Tool",
    "ToolError",
    "ToolInfo",
    "ToolOutcome",
    "ToolRegistry",
    "TraceRecorder",
    "TransientToolError",
    "redact",
]
__version__ = "0.3.0"
