"""Offline demo: an async tool exceeds its per-tool deadline and is cancelled.

Run with:  python examples/async_timeout_demo.py
"""

from __future__ import annotations

import asyncio

from agent_guard import (
    AsyncGuardedAgent,
    CallTool,
    Finish,
    Policy,
    Tool,
    ToolRegistry,
)


async def slow_lookup(query: str) -> str:
    try:
        await asyncio.sleep(10)
        return "unreachable"
    finally:
        print(f"[tool] slow_lookup({query!r}) cancelled, connection released")


class Planner:
    def __init__(self) -> None:
        self.step = 0

    def __call__(self, state, tools):
        self.step += 1
        if self.step == 1:
            return CallTool("slow_lookup", {"query": "annual report"})
        return Finish("lookup timed out; answering from local notes instead")


async def main() -> None:
    registry = ToolRegistry(
        [Tool("slow_lookup", slow_lookup, required=("query",), timeout_s=0.1)]
    )
    agent = AsyncGuardedAgent(
        registry,
        Planner(),
        policy=Policy(approval_at_or_above=None),
        tool_timeout_s=5.0,
    )
    started = asyncio.get_running_loop().time()
    result = await agent.run("look up the annual report")
    elapsed = asyncio.get_running_loop().time() - started

    observation = result.observations[0]
    print(f"status        : {result.status}")
    print(f"answer        : {result.answer}")
    print(f"tool outcome  : ok={observation.ok} error_code={observation.error_code}")
    print(f"attempts      : {observation.attempts}")
    print(f"elapsed       : {elapsed:.3f}s (timeout 0.1s)")
    print(f"trace kinds   : {[event['kind'] for event in result.trace]}")


if __name__ == "__main__":
    asyncio.run(main())
