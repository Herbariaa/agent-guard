"""Tool definitions and a registry with lightweight argument validation."""

from __future__ import annotations

import inspect
import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from .types import RiskLevel

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,47}$")


@dataclass(frozen=True, slots=True)
class ToolInfo:
    name: str
    description: str
    risk: RiskLevel
    required: tuple[str, ...]
    optional: tuple[str, ...]
    retryable: bool
    timeout_s: float | None = None
    idempotency_key_param: str | None = None


class Tool:
    """A named, typed-by-convention function that an agent may call."""

    def __init__(
        self,
        name: str,
        fn: Callable[..., Any],
        *,
        description: str = "",
        risk: RiskLevel = RiskLevel.READ_ONLY,
        required: Iterable[str] = (),
        optional: Iterable[str] = (),
        retryable: bool | None = None,
        timeout_s: float | None = None,
        idempotency_key_param: str | None = None,
    ) -> None:
        if not _NAME_RE.match(name):
            raise ValueError("tool name must match ^[a-z][a-z0-9_]{1,47}$")
        if not callable(fn):
            raise TypeError("fn must be callable")
        self.name = name
        self.fn = fn
        self.description = description
        self.risk = RiskLevel(risk)
        self.required = tuple(required)
        self.optional = tuple(optional)
        overlap = set(self.required) & set(self.optional)
        if overlap:
            raise ValueError(f"parameters cannot be both required and optional: {sorted(overlap)}")
        # Read-only tools are retryable by default; anything with side effects is not.
        self.retryable = (self.risk == RiskLevel.READ_ONLY) if retryable is None else bool(retryable)
        if timeout_s is not None and timeout_s <= 0:
            raise ValueError("timeout_s must be positive when set")
        self.timeout_s = timeout_s
        if idempotency_key_param is not None and (
            not isinstance(idempotency_key_param, str) or not idempotency_key_param.strip()
        ):
            raise ValueError("idempotency_key_param must be a non-empty parameter name")
        # Declaring an idempotency key does NOT make a write tool retryable;
        # retryable must still be opted into explicitly.
        self.idempotency_key_param = idempotency_key_param

    def info(self) -> ToolInfo:
        return ToolInfo(
            name=self.name,
            description=self.description,
            risk=self.risk,
            required=self.required,
            optional=self.optional,
            retryable=self.retryable,
            timeout_s=self.timeout_s,
            idempotency_key_param=self.idempotency_key_param,
        )

    def validate(self, args: Any) -> dict[str, Any]:
        if not isinstance(args, dict):
            raise ValueError("tool args must be an object/dict")
        key_param = self.idempotency_key_param
        required = self.required
        if key_param is not None and key_param not in required:
            required = required + (key_param,)
        missing = [name for name in required if name not in args]
        if missing:
            raise ValueError(f"missing required args: {', '.join(missing)}")
        allowed = set(self.required) | set(self.optional)
        if key_param is not None:
            allowed.add(key_param)
        unknown = [name for name in args if name not in allowed]
        if unknown:
            raise ValueError(f"unknown args: {', '.join(str(name) for name in unknown)}")
        if key_param is not None:
            key = args[key_param]
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"{key_param} must be a non-empty string")
        return args

    def invoke(self, args: dict[str, Any]) -> Any:
        validated = self.validate(args)
        return self.fn(**validated)

    async def ainvoke(self, args: dict[str, Any]) -> Any:
        """Invoke the tool from an event loop; awaits coroutine tools."""
        validated = self.validate(args)
        result = self.fn(**validated)
        if inspect.isawaitable(result):
            return await result
        return result


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def infos(self) -> list[ToolInfo]:
        return [tool.info() for tool in self._tools.values()]
