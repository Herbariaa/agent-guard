"""Policy and run-budget definitions."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .types import BudgetExceeded, RiskLevel


@dataclass(frozen=True)
class ApprovalRequest:
    """Everything a human approver needs to decide on a risky tool call."""

    run_id: str
    step: int
    tool: str
    description: str
    risk: int
    args: dict[str, Any]


@dataclass(frozen=True)
class Policy:
    """Static permission rules for one agent run.

    ``approval_at_or_above`` is the risk level at which a human approval is
    required.  Use ``None`` to disable human approval (for example in a batch
    job where the allowed tool list is already tight).  If approval is required
    and no handler is configured, the call is denied (fail closed).
    """

    allowed_tools: frozenset[str] | None = None
    denied_tools: frozenset[str] = frozenset()
    max_risk: RiskLevel = RiskLevel.IRREVERSIBLE
    approval_at_or_above: RiskLevel | None = RiskLevel.SIDE_EFFECT
    max_retries: int = 2
    retry_backoff_s: float = 0.0

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if self.retry_backoff_s < 0:
            raise ValueError("retry_backoff_s must be non-negative")

    def allows_tool(self, name: str) -> bool:
        if name in self.denied_tools:
            return False
        return self.allowed_tools is None or name in self.allowed_tools

    def requires_approval(self, risk: RiskLevel) -> bool:
        return self.approval_at_or_above is not None and risk >= self.approval_at_or_above


@dataclass
class Budget:
    """Hard limits enforced by the runtime; counters are mutated in place."""

    max_steps: int = 12
    max_tool_calls: int = 8
    max_seconds: float = 30.0
    max_tokens: int | None = None
    steps: int = 0
    tool_calls: int = 0
    tokens: int = 0
    started_at: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        if self.max_steps <= 0 or self.max_tool_calls <= 0 or self.max_seconds <= 0:
            raise ValueError("budget limits must be positive")
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive when set")

    def charge_step(self) -> None:
        if self.steps >= self.max_steps:
            raise BudgetExceeded("max_steps", self.max_steps)
        self.steps += 1

    def charge_tool_call(self) -> None:
        if self.tool_calls >= self.max_tool_calls:
            raise BudgetExceeded("max_tool_calls", self.max_tool_calls)
        self.tool_calls += 1

    def charge_tokens(self, count: int) -> None:
        if count <= 0 or self.max_tokens is None:
            return
        if self.tokens + count > self.max_tokens:
            raise BudgetExceeded("max_tokens", self.max_tokens)
        self.tokens += count

    def check_time(self, now: float) -> None:
        if now - self.started_at > self.max_seconds:
            raise BudgetExceeded("max_seconds", self.max_seconds)

    def usage(self, now: float | None = None) -> dict[str, Any]:
        current = time.monotonic() if now is None else now
        return {
            "steps": self.steps,
            "tool_calls": self.tool_calls,
            "tokens": self.tokens,
            "elapsed_seconds": round(max(0.0, current - self.started_at), 4),
        }
