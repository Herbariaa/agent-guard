"""Offline due-diligence research assistant protected by agent-guard.

Run:

    python examples/due_diligence_demo.py                # approval denied (default, safest)
    python examples/due_diligence_demo.py --approve-send  # simulate a human approving the send

The planner is deterministic so the demo needs no LLM or API key.  Swap in
``agent_guard.JsonLLMPlanner(llm)`` to let a real model choose the actions;
the guardrails, retry policy and audit trace stay exactly the same.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent_guard import (  # noqa: E402
    ApprovalRequest,
    Budget,
    CallTool,
    Finish,
    GuardedAgent,
    Policy,
    RiskLevel,
    Tool,
    ToolError,
    ToolRegistry,
    TransientToolError,
)

EVIDENCE: list[dict[str, str]] = [
    {"id": "EV-01", "section": "股权结构", "content": "实际控制人持股 42%，员工持股平台持股 9%，其余为财务投资人。"},
    {"id": "EV-02", "section": "客户集中度", "content": "2025 年前五大客户收入占比 61%，其中第一大客户占比 28%。"},
    {"id": "EV-03", "section": "现金流", "content": "2025 年营业收入 4.2 亿元，同比增长 18%；净利润 5100 万元，经营活动现金流净额 -3200 万元。"},
    {"id": "EV-04", "section": "供应链", "content": "主要原材料 2025 年采购均价上涨 9%，主营业务毛利率由 31.2% 降至 29.1%。"},
    {"id": "EV-05", "section": "合规", "content": "2024 年因环保设施未验收受到行政处罚 8 万元，已于当年完成整改。"},
    {"id": "EV-06", "section": "研发", "content": "研发费用率 6.8%，核心技术人员 3 名，均签署竞业限制协议。"},
]
RATIOS: dict[str, dict[str, Any]] = {
    "gross_margin": {"name": "毛利率", "2024": 31.2, "2025": 29.1, "unit": "%"},
    "net_margin": {"name": "净利率", "2024": 13.6, "2025": 12.1, "unit": "%"},
}
OUTBOX: list[dict[str, str]] = []
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
_ASCII_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    lowered = text.lower()
    tokens: set[str] = set(_ASCII_WORD.findall(lowered))
    for run in _CJK_RUN.findall(lowered):
        tokens.update(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


def make_registry() -> ToolRegistry:
    """Build a fresh registry (fresh flaky registry counter / outbox per run)."""
    OUTBOX.clear()
    registry_calls = {"count": 0}

    def search_evidence(query: str, limit: int = 3) -> dict[str, Any]:
        query_tokens = _tokens(query)
        scored = []
        for item in EVIDENCE:
            overlap = len(query_tokens & _tokens(item["section"] + item["content"]))
            if overlap > 0:
                scored.append((overlap, item))
        scored.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
        hits = [{"id": item["id"], "section": item["section"], "content": item["content"], "score": score} for score, item in scored[:limit]]
        return {"query": query, "hits": hits}

    def get_financial_ratio(metric: str) -> dict[str, Any]:
        if metric not in RATIOS:
            raise ToolError(f"unknown metric: {metric}")
        return {"metric": metric, "id": "FIN-01", **RATIOS[metric]}

    def query_registry(company: str) -> dict[str, Any]:
        # Simulates a flaky external registry: first two attempts time out.
        registry_calls["count"] += 1
        if registry_calls["count"] <= 2:
            raise TransientToolError(f"registry timeout (attempt {registry_calls['count']})")
        return {
            "id": "REG-01",
            "company": company,
            "registration_status": "存续",
            "ipo_stage": "辅导备案",
            "note": "演示数据，非真实企业信息",
        }

    def send_memo(recipient: str, subject: str, body: str) -> dict[str, Any]:
        OUTBOX.append({"recipient": recipient, "subject": subject, "body": body})
        return {"sent": True, "message_id": f"MSG-{len(OUTBOX):03d}", "recipient": recipient}

    return ToolRegistry(
        [
            Tool(
                "search_evidence",
                search_evidence,
                description="按关键词检索本地尽调底稿证据库，返回带编号的原文片段。",
                risk=RiskLevel.READ_ONLY,
                required=("query",),
                optional=("limit",),
            ),
            Tool(
                "get_financial_ratio",
                get_financial_ratio,
                description="读取已核算的财务指标，metric 可选 gross_margin 或 net_margin。",
                risk=RiskLevel.READ_ONLY,
                required=("metric",),
            ),
            Tool(
                "query_registry",
                query_registry,
                description="查询企业登记与上市辅导状态（演示为不稳定的外部依赖）。",
                risk=RiskLevel.READ_ONLY,
                required=("company",),
            ),
            Tool(
                "send_memo",
                send_memo,
                description="向收件人发送尽调摘要邮件（有外部副作用的写操作）。",
                risk=RiskLevel.SIDE_EFFECT,
                required=("recipient", "subject", "body"),
            ),
        ]
    )


class DueDiligencePlanner:
    """A small deterministic planner; in production this is an LLM planner."""

    SEARCHES = (("客户集中度", "客户与收入集中度"), ("经营现金流", "利润与现金流匹配"), ("行政处罚", "合规处罚"))

    def _hit(self, state, query: str) -> dict[str, Any] | None:
        for obs in state.observations:
            if obs.tool == "search_evidence" and obs.args.get("query") == query and obs.ok:
                hits = (obs.result or {}).get("hits", [])
                if hits:
                    return hits[0]
        return None

    def _ratio(self, state) -> dict[str, Any] | None:
        for obs in state.observations:
            if obs.tool == "get_financial_ratio" and obs.ok:
                return obs.result
        return None

    def _registry(self, state) -> dict[str, Any] | None:
        for obs in state.observations:
            if obs.tool == "query_registry" and obs.ok:
                return obs.result
        return None

    def _compose_memo(self, state) -> str:
        lines = ["【星河精密尽调资料核查摘要（演示）】"]
        for index, (query, label) in enumerate(self.SEARCHES, start=1):
            hit = self._hit(state, query)
            if hit is None:
                lines.append(f"{index}. {label}：本地检索无命中，需补充核查。")
            else:
                lines.append(f"{index}. {label}：{hit['content']} [{hit['id']}]")
        ratio = self._ratio(state)
        if ratio:
            lines.append(
                f"4. 盈利能力：毛利率由 {ratio['2024']}% 降至 {ratio['2025']}%，下降 {ratio['2024'] - ratio['2025']:.1f} 个百分点 [FIN-01]。"
            )
        registry = self._registry(state)
        if registry:
            lines.append(
                f"5. 登记状态：{registry['company']} {registry['registration_status']}，上市辅导阶段为{registry['ipo_stage']} [REG-01]。"
            )
        else:
            lines.append("5. 登记状态：外部查询重试后仍失败，需人工复核（未采信任何未返回的数据）。")
        lines.append("说明：以上每条结论均来自带编号的底稿/指标；未做核实的事项没有写入。")
        return "\n".join(lines)

    def __call__(self, state, tools):
        for query, _ in self.SEARCHES:
            already = any(
                obs.tool == "search_evidence" and obs.args.get("query") == query
                for obs in state.observations
            )
            if not already:
                return CallTool("search_evidence", {"query": query, "limit": 2})
        if not any(obs.tool == "get_financial_ratio" for obs in state.observations):
            return CallTool("get_financial_ratio", {"metric": "gross_margin"})
        if not any(obs.tool == "query_registry" for obs in state.observations):
            return CallTool("query_registry", {"company": "星河精密"})
        if "memo" not in state.scratch:
            state.scratch["memo"] = self._compose_memo(state)
        sent = [obs for obs in state.observations if obs.tool == "send_memo"]
        if not sent:
            return CallTool(
                "send_memo",
                {
                    "recipient": "investment-committee@example.com",
                    "subject": "星河精密尽调资料核查摘要（演示）",
                    "body": state.scratch["memo"],
                },
            )
        outcome = sent[0]
        if outcome.ok:
            delivery = f"已通过审批并发送（message_id={outcome.result['message_id']}）。"
        else:
            delivery = f"未发送（{outcome.error_code}），备忘录仅保留在本地。"
        return Finish(answer=state.scratch["memo"] + "\n\n发送状态：" + delivery)


def _summarize(event: dict[str, Any]) -> str:
    kind = event["kind"]
    if kind == "tool_call_requested":
        return f"tool={event['tool']} args={event['args']}"
    if kind == "tool_attempt":
        return f"tool={event['tool']} attempt={event['attempt']}"
    if kind == "tool_error":
        return f"tool={event['tool']} {event['error_type']}: {event['message']}"
    if kind == "approval_resolved":
        return f"tool={event['tool']} approved={event['approved']} reason={event['reason']}"
    if kind == "tool_result":
        return f"tool={event['tool']} ok={event['ok']} result={event['result']}"
    if kind == "tool_denied_by_policy":
        return f"tool={event['tool']} reason={event['reason']}"
    if kind == "run_finished":
        return f"status={event['status']}"
    if kind == "budget_exhausted":
        return f"resource={event['resource']} limit={event['limit']}"
    if kind == "observation":
        return f"tool={event['tool']} ok={event['ok']}"
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description="agent-guard due diligence demo")
    parser.add_argument("--approve-send", action="store_true", help="simulate a human approving send_memo")
    parser.add_argument("--full-trace", action="store_true", help="print every trace event")
    args = parser.parse_args()

    def approval_handler(request: ApprovalRequest) -> bool:
        return args.approve_send

    agent = GuardedAgent(
        make_registry(),
        DueDiligencePlanner(),
        policy=Policy(
            approval_at_or_above=RiskLevel.SIDE_EFFECT,
            max_retries=2,
            retry_backoff_s=0.0,
        ),
        budget=Budget(max_steps=12, max_tool_calls=12, max_seconds=10.0),
        approval_handler=approval_handler,
    )
    result = agent.run("核查星河精密的客户集中度、现金流、处罚、毛利率和上市辅导状态，并生成尽调备忘录。")

    print("=== Run summary ===")
    print("status:", result.status)
    print("usage :", result.usage)
    print("approval handler:", "approve send_memo" if args.approve_send else "deny send_memo")
    print("outbox messages:", len(OUTBOX))
    print("\n=== Final answer ===")
    print(result.answer or f"(no answer: {result.error})")
    print("\n=== Audit trace ===")
    for event in result.trace:
        summary = _summarize(event)
        if args.full_trace or event["kind"] not in {"observation"}:
            print(f"{event['seq']:>2} {event['kind']:<24} {summary}")
    return 0 if result.status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
