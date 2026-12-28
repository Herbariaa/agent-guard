"""Guarded agent loop: policy → approval → budget → retry → audit trace."""

from __future__ import annotations

import time
from typing import Any, Callable

from .idempotency import (
    IdempotencyReservation,
    IdempotencyStore,
    InMemoryIdempotencyStore,
    fingerprint_call,
)
from .policy import ApprovalRequest, Budget, Policy
from .registry import Tool, ToolInfo, ToolRegistry
from .trace import TraceRecorder, redact
from .types import (
    AgentState,
    BudgetExceeded,
    CallTool,
    Finish,
    Observation,
    PlannerError,
    RunResult,
    ToolError,
    ToolOutcome,
)

Planner = Callable[[AgentState, list[ToolInfo]], Any]
ApprovalHandler = Callable[[ApprovalRequest], bool]


class GuardedAgent:
    """Runs a planner loop in which every tool call passes through guardrails.

    Guardrail order for each tool action:

    1. registry lookup (unknown tools are rejected, never executed)
    2. allow/deny list and maximum risk level
    3. argument validation
    4. idempotency lookup for tools declaring ``idempotency_key_param``
       (replay a stored result, reject a conflicting payload)
    5. human approval when the tool's risk level requires it (fail closed)
    6. budget charge per attempt, then execution with retry for transient errors

    Policy rejections are returned to the planner as an unsuccessful
    observation (``ok=False`` with an ``error_code``) so the agent can adapt
    instead of crashing.  Exhausting the budget ends the run.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        planner: Planner,
        *,
        policy: Policy | None = None,
        budget: Budget | None = None,
        approval_handler: ApprovalHandler | None = None,
        trace: TraceRecorder | None = None,
        idempotency_store: IdempotencyStore | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.registry = registry
        self.planner = planner
        self.policy = policy or Policy()
        self.budget = budget or Budget()
        self.approval_handler = approval_handler
        self.trace = trace or TraceRecorder()
        self.idempotency_store: IdempotencyStore = (
            idempotency_store if idempotency_store is not None else InMemoryIdempotencyStore()
        )
        self.clock = clock
        self.sleeper = sleeper

    # ------------------------------------------------------------------ public
    def run(self, goal: str) -> RunResult:
        self.trace.record("run_started", goal=goal)
        state = AgentState(goal=goal)
        try:
            while True:
                self.budget.charge_step()
                self.budget.check_time(self.clock())
                step = self.budget.steps
                try:
                    action = self.planner(state, self.registry.infos())
                except Exception as exc:  # planner bugs must not escape as crashes
                    self.trace.record("planner_error", step=step, error=str(exc))
                    return self._finish("planner_error", None, state, error=f"planner error: {exc}")
                if isinstance(action, Finish):
                    return self._finish("completed", action.answer, state)
                if not isinstance(action, CallTool):
                    message = f"planner returned unsupported action: {type(action).__name__}"
                    self.trace.record("planner_error", step=step, error=message)
                    return self._finish("planner_error", None, state, error=message)

                outcome = self._execute(action.name, action.args, step)
                state.observations.append(
                    Observation(
                        step=step,
                        tool=action.name,
                        args=redact(action.args),
                        ok=outcome.ok,
                        result=outcome.result,
                        error_code=outcome.error_code,
                        error_message=outcome.error_message,
                        attempts=outcome.attempts,
                        approved=outcome.approved,
                        replayed=outcome.replayed,
                    )
                )
                self.trace.record(
                    "observation",
                    step=step,
                    tool=action.name,
                    ok=outcome.ok,
                    error_code=outcome.error_code,
                )
        except BudgetExceeded as exc:
            self.trace.record("budget_exhausted", resource=exc.resource, limit=exc.limit)
            return self._finish("budget_exhausted", None, state, error=str(exc))

    # ----------------------------------------------------------------- internal
    def _finish(
        self, status: str, answer: str | None, state: AgentState, error: str | None = None
    ) -> RunResult:
        self.trace.record("run_finished", status=status, error=error)
        return RunResult(
            status=status,
            answer=answer,
            observations=list(state.observations),
            trace=self.trace.to_dicts(),
            usage=self.budget.usage(self.clock()),
            error=error,
        )

    def _rejected(
        self,
        tool: str,
        code: str,
        message: str,
        started: float,
        *,
        approved: bool | None = None,
    ) -> ToolOutcome:
        return ToolOutcome(
            tool=tool,
            ok=False,
            error_code=code,
            error_message=message,
            attempts=0,
            approved=approved,
            duration_ms=round((self.clock() - started) * 1000.0, 3),
        )

    def _reserve_idempotency(
        self, tool: Tool, name: str, args: Any, step: int
    ) -> tuple[str | None, IdempotencyReservation | None]:
        key_param = tool.idempotency_key_param
        if key_param is None:
            return None, None
        key = args[key_param]
        fingerprint = fingerprint_call(name, args, exclude=(key_param,))
        reservation = self.idempotency_store.acquire(key, fingerprint)
        if reservation.status == "acquired":
            self.trace.record("idempotency_acquired", step=step, tool=name, key=key)
        return key, reservation

    def _idempotency_rejected(
        self, name: str, key: str, reservation: IdempotencyReservation, started: float, step: int
    ) -> ToolOutcome:
        if reservation.status == "conflict":
            code = "idempotency_conflict"
            reason = "payload_mismatch"
            message = (
                f"idempotency key {key!r} was already used for a different tool or arguments"
            )
        else:
            code = "idempotency_in_progress"
            reason = "in_progress"
            message = f"idempotency key {key!r} is already in progress"
        self.trace.record(
            "idempotency_conflict", step=step, tool=name, key=key, reason=reason, error_code=code
        )
        return self._rejected(name, code, message, started)

    def _execute(self, name: str, args: Any, step: int) -> ToolOutcome:
        started = self.clock()
        self.trace.record("tool_call_requested", step=step, tool=name, args=redact(args))
        tool = self.registry.get(name)
        if tool is None:
            return self._rejected(name, "unknown_tool", f"tool not registered: {name}", started)
        if not self.policy.allows_tool(name):
            self.trace.record("tool_denied_by_policy", step=step, tool=name, reason="allowlist/denylist")
            return self._rejected(
                name, "tool_not_allowed", f"tool not allowed by policy: {name}", started
            )
        if tool.risk > self.policy.max_risk:
            self.trace.record(
                "tool_denied_by_policy",
                step=step,
                tool=name,
                reason=f"risk {tool.risk.label} exceeds max_risk {self.policy.max_risk.label}",
            )
            return self._rejected(
                name,
                "risk_exceeds_policy",
                f"tool {name} risk {tool.risk.label} exceeds max_risk {self.policy.max_risk.label}",
                started,
            )
        try:
            tool.validate(args)
        except ValueError as exc:
            return self._rejected(name, "invalid_arguments", str(exc), started)

        idem_key, reservation = self._reserve_idempotency(tool, name, args, step)
        if reservation is not None:
            if reservation.status == "replay":
                record = reservation.record
                self.trace.record("idempotency_replay", step=step, tool=name, key=idem_key)
                return ToolOutcome(
                    tool=name,
                    ok=True,
                    result=record.result if record is not None else None,
                    attempts=0,
                    duration_ms=round((self.clock() - started) * 1000.0, 3),
                    replayed=True,
                )
            if reservation.status in ("conflict", "in_progress"):
                return self._idempotency_rejected(name, idem_key or "", reservation, started, step)

        approved: bool | None = None
        if self.policy.requires_approval(tool.risk):
            request = ApprovalRequest(
                run_id=self.trace.run_id,
                step=step,
                tool=name,
                description=tool.description,
                risk=int(tool.risk),
                args=redact(args),
            )
            self.trace.record(
                "approval_requested", step=step, tool=name, risk=tool.risk.label, args=redact(args)
            )
            granted = False
            reason = "approval_handler_missing"
            if self.approval_handler is not None:
                try:
                    granted = bool(self.approval_handler(request))
                    reason = "approved" if granted else "rejected_by_approver"
                except Exception as exc:  # fail closed
                    granted = False
                    reason = f"approval_handler_error: {type(exc).__name__}: {exc}"
            approved = granted
            self.trace.record(
                "approval_resolved", step=step, tool=name, approved=granted, reason=reason
            )
            if not granted:
                if idem_key is not None:
                    self.idempotency_store.release(idem_key)
                return self._rejected(
                    name, "approval_denied", f"approval denied: {reason}", started, approved=False
                )

        max_attempts = 1 + (self.policy.max_retries if tool.retryable else 0)
        stored = False
        try:
            for attempt in range(1, max_attempts + 1):
                self.budget.charge_tool_call()
                self.budget.check_time(self.clock())
                self.trace.record("tool_attempt", step=step, tool=name, attempt=attempt)
                try:
                    result = tool.invoke(args)
                except ToolError as exc:
                    retryable = bool(exc.retryable) and tool.retryable
                    self.trace.record(
                        "tool_error",
                        step=step,
                        tool=name,
                        attempt=attempt,
                        error_type=type(exc).__name__,
                        message=redact(str(exc)),
                        retryable=retryable,
                    )
                    if retryable and attempt < max_attempts:
                        delay = self.policy.retry_backoff_s * (2 ** (attempt - 1))
                        if delay > 0:
                            self.sleeper(delay)
                        continue
                    code = "retries_exhausted" if retryable else "tool_error"
                    return ToolOutcome(
                        tool=name,
                        ok=False,
                        error_code=code,
                        error_message=str(exc),
                        attempts=attempt,
                        approved=approved,
                        duration_ms=round((self.clock() - started) * 1000.0, 3),
                    )
                except Exception as exc:  # unexpected bug inside a tool
                    self.trace.record(
                        "tool_error",
                        step=step,
                        tool=name,
                        attempt=attempt,
                        error_type=type(exc).__name__,
                        message=redact(str(exc)),
                        retryable=False,
                    )
                    return ToolOutcome(
                        tool=name,
                        ok=False,
                        error_code="tool_exception",
                        error_message=f"{type(exc).__name__}: {exc}",
                        attempts=attempt,
                        approved=approved,
                        duration_ms=round((self.clock() - started) * 1000.0, 3),
                    )
                if idem_key is not None:
                    self.idempotency_store.complete(idem_key, result)
                    stored = True
                    self.trace.record("idempotency_stored", step=step, tool=name, key=idem_key)
                duration = round((self.clock() - started) * 1000.0, 3)
                self.trace.record(
                    "tool_result",
                    step=step,
                    tool=name,
                    attempt=attempt,
                    ok=True,
                    result=redact(result),
                    duration_ms=duration,
                )
                return ToolOutcome(
                    tool=name,
                    ok=True,
                    result=result,
                    attempts=attempt,
                    approved=approved,
                    duration_ms=duration,
                )
        finally:
            if idem_key is not None and not stored:
                self.idempotency_store.release(idem_key)
        raise PlannerError("unreachable: tool execution loop exited without a result")
