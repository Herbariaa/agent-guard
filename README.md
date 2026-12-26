# agent-guard

**给工具调用型 Agent 加一层可审计、可拒绝的运行时护栏**：统一管理工具注册与参数校验、风险分级与白名单、人工审批（fail-closed）、步数/调用/时间/token 预算、只读工具瞬时重试、敏感信息脱敏与 JSONL 审计轨迹。零第三方依赖（核心库只用到标准库），可配合任意 planner / LLM 使用。

> 个人开源工程练习项目，演示企业与数据（「星河精密」等）均为虚构合成内容，不来自任何公司或真实业务系统。

## 为什么做这个项目

Agent 项目 demo 里常见的隐患不是「模型不够聪明」，而是**工具调用没有边界**：

- 模型幻觉出一个不存在的工具，或给参数多塞了一个 `api_key`；
- 一个「发送邮件 / 写数据库」的动作没有人工确认就执行了；
- 外部接口超时后，对**非幂等写操作**盲目重试，造成重复扣款或重复发送；
- 循环停不下来，消耗完 token / 调用额度才发现；
- 出问题后想看「它到底做了什么」，却只有一段复述出来的自然语言，没有可核对的调用记录。

`agent-guard` 把这些问题收敛到一条强制路径上：**任何工具调用都必须经过 `GuardedAgent`**，顺序是 注册表 → 策略 → 参数校验 → 审批 → 预算 → 重试 → 执行 → 审计轨迹。被拒绝的调用不会执行，而是作为 `ok=False` 的 `Observation` 回传给 planner，让它自行调整或收尾。

## 30 秒上手

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                         # 27 passed

# 默认场景：拒绝 send_memo 审批 → 备忘录仍生成，但不会外发
python examples/due_diligence_demo.py

# 审批通过场景：send_memo 执行一次，outbox 收到 1 条
python examples/due_diligence_demo.py --approve-send
```

核心用法：

```python
from agent_guard import (
    Budget, CallTool, Finish, GuardedAgent, Policy, RiskLevel, Tool, ToolRegistry,
)

registry = ToolRegistry([
    Tool("search", search_fn, required=("query",)),                          # READ_ONLY，可重试
    Tool("send_mail", send_fn, risk=RiskLevel.SIDE_EFFECT, required=("to", "body")),
])

agent = GuardedAgent(
    registry,
    planner,                                   # callable(state, tools) -> CallTool | Finish
    policy=Policy(approval_at_or_above=RiskLevel.SIDE_EFFECT, max_retries=2, retry_backoff_s=0.5),
    budget=Budget(max_steps=12, max_tool_calls=8, max_seconds=30, max_tokens=40_000),
    approval_handler=human_approve,           # 未配置或抛异常 → 一律拒绝
    trace=trace,                               # trace.write_jsonl("runs/trace.jsonl") 落盘
)
result = agent.run("核查星河精密的客户集中度、现金流和处罚情况并生成备忘录")
print(result.status, result.answer, result.usage)
```

不自带 LLM 也可用：`planner` 是一个普通可调用对象；仓库里的演示 planner 是确定性的。要接大模型，使用 `JsonLLMPlanner(llm)`（`llm.generate(system=..., user=...)` 返回 JSON），运行时仍会执行同样完整的护栏检查。

## 护栏流程

```mermaid
flowchart TD
    A[Planner: state + tools] -->|CallTool / Finish| B{action?}
    B -->|Finish| Z[RunResult completed]
    B -->|CallTool| C[registry lookup<br/>unknown_tool]
    C --> D[policy<br/>allow/deny/max_risk]
    D --> E[validate args<br/>invalid_arguments]
    E --> F{risk ≥ approval threshold?}
    F -->|是| G[approval_handler<br/>无 handler / 拒绝 / 异常 → approval_denied]
    F -->|否| H
    G -->|allowed| H[budget charge per attempt<br/>max_steps / max_tool_calls / max_seconds / max_tokens]
    H --> I[execute tool]
    I -->|ok| J[Observation ok=True + trace]
    I -->|TransientToolError 且 tool.retryable| K[backoff → retry]
    K --> H
    I -->|其他错误| L[Observation ok=False + trace]
    J --> M[Planner 下一步]
    L --> M
    M --> A
    H -->|BudgetExceeded| Y[RunResult budget_exhausted]
```

### 具体规则

| 风险等级 | 默认是否可重试 | 示例 |
| --- | --- | --- |
| `READ_ONLY = 0` | 是 | 检索、读取指标、查询登记信息 |
| `SIDE_EFFECT = 1` | 否 | 发邮件、写 CRM、提交工单 |
| `IRREVERSIBLE = 2` | 否 | 删除数据、付款、发布 |

- **策略**：`allowed_tools` / `denied_tools` 白黑名单；`max_risk` 上限；`approval_at_or_above` 审批阈值；`max_retries` 与指数退避 `retry_backoff_s`。
- **审批 fail-closed**：`approval_handler` 缺失、返回假值或抛异常，均按拒绝处理；审批器收到的是**脱敏后**的参数（`api_key` 等键显示为 `***`），而工具真正执行时拿到的仍是原始参数。
- **重试只针对「可重试的瞬时错误」**：异常需是 `TransientToolError`（`ToolError.retryable=True`）且 `tool.retryable=True`。默认只有只读工具可重试；写工具即使抛瞬时异常也只执行一次，避免「超时但实际已成功」的重复副作用。每次重试都计入 `max_tool_calls`。
- **预算**：`max_steps`、`max_tool_calls`、`max_seconds`、`max_tokens`；超限时整个 run 以 `budget_exhausted` 结束，`trace` 中记录被触发的资源与上限，`usage` 给出实际消耗。
- **失败可适应**：策略拒绝 / 参数不合法 / 重试耗尽 / 未知工具均以 `Observation(error_code=...)` 回传，不抛给 planner；planner 可据此改走本地降级路径。
- **审计轨迹**：每个事件带 `seq`、UTC `ts`、`run_id`、`kind`；覆盖 `run_started`、`tool_call_requested`、`tool_attempt`、`tool_error`、`approval_requested/resolved`、`tool_result`、`observation`、`budget_exhausted`、`planner_error`、`run_finished`；`TraceRecorder.write_jsonl()` 可追加落盘。长字符串截断、密钥类字段与 `Bearer` token 自动脱敏。

## 端到端演示：尽调资料核查助手

演示脚本：[`examples/due_diligence_demo.py`](examples/due_diligence_demo.py)（虚构公司「星河精密」、本地 6 条证据 + 2 个指标 + 1 个会抖动的外部登记查询）。

它串联了全部机制：

1. 4 次只读检索/指标读取，结果带证据编号（`EV-02`、`FIN-01` …）；
2. 外部登记接口前两次抛 `TransientToolError`，指数退避（演示中 backoff=0）后第 3 次成功，`trace` 中留下 2 条 `tool_error` 与 3 条 `tool_attempt`；
3. 生成逐条带编号的尽调摘要后，尝试调用 `send_memo`（`SIDE_EFFECT`），触发审批；
4. 默认场景审批人拒绝 → `approval_denied`，`outbox` 为 0，但运行仍 `completed`，回答中注明「未发送，备忘录仅保留在本地」；
5. `--approve-send` 时审批通过 → `send_memo` 执行一次，`outbox` 为 1，`message_id=MSG-001`。

本机实际输出摘要：

```text
# 默认（拒绝发送）
status: completed
usage : {'steps': 7, 'tool_calls': 7, 'tokens': 0, 'elapsed_seconds': 0.0009}
outbox messages: 0
...
发送状态：未发送（approval_denied），备忘录仅保留在本地。
 19 tool_attempt              tool=query_registry attempt=1
 20 tool_error                tool=query_registry TransientToolError: registry timeout (attempt 1)
 21 tool_attempt              tool=query_registry attempt=2
 22 tool_error                tool=query_registry TransientToolError: registry timeout (attempt 2)
 23 tool_attempt              tool=query_registry attempt=3
 24 tool_result               tool=query_registry ok=True ...
 28 approval_resolved        tool=send_memo approved=False reason=rejected_by_approver

# --approve-send
usage : {'steps': 7, 'tool_calls': 8, 'tokens': 0, 'elapsed_seconds': 0.0006}
outbox messages: 1
发送状态：已通过审批并发送（message_id=MSG-001）。
```

## 目录结构

```text
agent_guard/
  types.py      RiskLevel / ToolOutcome / CallTool / Finish / Observation / RunResult / 异常
  policy.py     Policy / ApprovalRequest / Budget（并用 BudgetExceeded）
  registry.py   Tool / ToolRegistry / 参数校验
  runtime.py    GuardedAgent：主循环与 _execute 护栏链路
  trace.py      redact / TraceRecorder（JSONL 导出）
  planners.py   JsonLLMPlanner（OpenAI 兼容风格 llm.generate 适配）
examples/due_diligence_demo.py
tests/          27 个测试
```

## 测试覆盖（27 passed）

- 注册表：工具名格式、重复注册、缺失/多余参数、非 dict 参数；
- 策略：未知工具、白名单、黑名单、`max_risk`、参数校验先于审批；
- 审批：无 handler 拒绝、显式拒绝、handler 抛异常拒绝（均不执行工具）、批准执行一次、审批参数脱敏；
- 重试：瞬时错误指数退避后成功（`attempts=3`，sleep 序列 `[0.5, 1.0]`）、重试耗尽 `retries_exhausted`、非重试 `ToolError` 不重试、意外异常 `tool_exception` 不重试、写工具瞬时错误不重试；
- 预算：`max_steps`、`max_tool_calls`（重试也计数）、`max_seconds`（假时钟推进）、`max_tokens`；
- 审计：脱敏、截断、JSONL 导出结构；
- planner：JSON 解析（含 fenced code block）、四种畸形回复、LLM 输出非法 → `planner_error`、拒绝后的 observation 回传。

## 设计取舍与边界

- **为什么策略不在 Prompt 里**：Prompt 要求「不要调用危险工具」是可被诱导绕过的软约束；本项目把权限、预算、审批放在模型之外的代码层，模型只能提出动作，不能自己批准。
- **写操作不自动重试**：重试的前提是幂等。对可能已经成功但响应超时的写调用，自动重试会制造重复副作用；要重试需显式设置 `retryable=True` 并配合幂等键（本项目未内置幂等键存储）。
- **没有强制中断工具**：`max_seconds` 在步骤与尝试前检查；若某个工具函数本身阻塞不返回，本库无法抢占式中断。生产环境应把工具放到子进程 / 独立线程并设置超时强制终止。
- **审批是同步回调**：未实现持久化审批队列、审批超时与多级审批；`approval_handler` 应自行处理这些。
- **未实现**：跨进程/分布式预算、断点续跑与状态持久化、异步工具、真实 LLM 端到端评测、工具输出内容的安全过滤（如间接 prompt injection）。`JsonLLMPlanner` 只做 JSON 结构与动作类型校验，不保证模型选择的工具语义合理，这依赖工具白名单和审批兜底。
- **roadmap**：幂等键存储、异步 runtime 与工具超时子进程隔离、OTel/OpenTelemetry 导出、审批 Web 控制台、与 LangGraph 节点包装的适配层。

## 与简历方向的对应

这个项目服务于简历中「Agent 工作流、工具调用、超时重试与降级、日志与指标监控」这些方向的公开可验证样例：不是再做一个聊天机器人，而是把 Agent 可靠落地时最容易出事的一层——**谁能调用什么、需要谁批准、失败怎么办、用完额度怎么办、事后怎么查**——做成可读、可测、可复用的代码。

## License

[MIT](LICENSE) © 2026 Chenglin Du
