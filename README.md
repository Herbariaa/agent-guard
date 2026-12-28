# agent-guard

面向工具调用型 Agent 的运行时检查库，提供工具注册与参数校验、风险分级、人工审批、运行预算、重试控制、单工具硬超时（异步运行时）、敏感信息脱敏和 JSONL 审计轨迹。

核心库只使用 Python 标准库，可以与任意 planner 或 LLM 客户端配合。示例中的公司、人员和数据均为虚构。

## 背景

Agent 在调用工具时经常需要处理以下问题：

- 模型给出未注册的工具名，或在参数中传入多余字段；
- 发送邮件、写数据库等操作没有经过人工确认就执行；
- 外部接口超时后对非幂等写操作进行重试，产生重复副作用；
- 循环无法停止，直到耗尽 token 或调用额度；
- 排查问题时缺少结构化的调用记录。

`agent-guard` 在 planner 和工具之间增加一层检查。所有工具调用都通过 `GuardedAgent` 执行，依次经过：注册表 → 策略 → 参数校验 → 审批 → 预算 → 重试 → 执行 → 审计轨迹。被策略拒绝的调用不会执行，而是作为 `ok=False` 的 `Observation` 返回给 planner，由 planner 调整后续动作或结束运行。

## 安装与快速开始

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                         # 37 个测试

# 默认拒绝 send_memo 审批：生成备忘录，但不发送
python examples/due_diligence_demo.py

# 审批通过：send_memo 执行一次，outbox 收到 1 条
python examples/due_diligence_demo.py --approve-send

# 异步运行时：0.1s 超时的 async 工具被取消并释放资源，run 继续
python examples/async_timeout_demo.py
```

基本用法：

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
    approval_handler=human_approve,           # 未配置或抛异常时按拒绝处理
    trace=trace,                               # trace.write_jsonl("runs/trace.jsonl")
)
result = agent.run("核查星河精密的客户集中度、现金流和处罚情况并生成备忘录")
print(result.status, result.answer, result.usage)
```

## 异步运行时与单工具硬超时

`AsyncGuardedAgent` 在同一套护栏流程（策略 → 参数校验 → 审批 → 预算 → 重试 → 审计）之上，为**每次工具尝试**增加一个硬超时：

```python
import asyncio
from agent_guard import AsyncGuardedAgent, CallTool, Finish, Tool, ToolRegistry

async def fetch_profile(user_id: str) -> str:   # 协程工具
    await asyncio.sleep(10)

registry = ToolRegistry([
    Tool("fetch_profile", fetch_profile, required=("user_id",), timeout_s=0.5),  # 单工具覆盖
])

async def main():
    agent = AsyncGuardedAgent(
        registry,
        planner,                    # 同步或 async 可调用对象均可
        approval_handler=approve,   # 同步或 async 审批器均可
        tool_timeout_s=30.0,        # 未设置 timeout_s 的工具使用该默认值
    )
    result = await agent.run("查询用户档案")
    print(result.status, result.observations[0].error_code)   # completed tool_timeout

asyncio.run(main())
```

- **async 工具**在独立 `asyncio.Task` 中执行。超时后任务被 `cancel()`，并在 `cleanup_grace_s`（默认 0.1s）内等待其 `finally` 清理完成；trace 记录 `tool_timeout`。
- **同步工具**放到 daemon 工作线程执行。超时后 run 立即拿到 `tool_timeout` 并继续，不再等待该线程；但 Python 无法强制杀死线程，函数本身会在后台运行到返回。对不可信或可能永久阻塞的代码，请放到子进程。
- 超时作为普通失败 `Observation(error_code="tool_timeout")` 返回给 planner，由 planner 决定跳过、换工具或结束；**不会自动重试**（即使只读工具允许重试）。
- `Tool(..., timeout_s=...)` 可为单个工具设置期限，未设置时回退到 agent 的 `tool_timeout_s`（默认 30s）。`timeout_s` / `tool_timeout_s` 必须为正数。

`planner` 是普通可调用对象，演示中的 planner 是确定性的，不需要 LLM。接入大模型时可使用 `JsonLLMPlanner(llm)`，它要求 `llm.generate(system=..., user=...)` 返回 JSON；所有工具动作仍会经过相同的检查流程。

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

### 规则

| 风险等级 | 默认可重试 | 示例 |
| --- | --- | --- |
| `READ_ONLY = 0` | 是 | 检索、读取指标、查询登记信息 |
| `SIDE_EFFECT = 1` | 否 | 发邮件、写 CRM、提交工单 |
| `IRREVERSIBLE = 2` | 否 | 删除数据、付款、发布 |

- **策略**：`allowed_tools` / `denied_tools` 白黑名单，`max_risk` 上限，`approval_at_or_above` 审批阈值，`max_retries` 与指数退避 `retry_backoff_s`。
- **审批**：`approval_handler` 缺失、返回假值或抛异常时均按拒绝处理。审批器收到的是脱敏后的参数（`api_key` 等键显示为 `***`），工具实际执行时仍使用原始参数。
- **重试**：只有异常为 `TransientToolError`（`ToolError.retryable=True`）且 `tool.retryable=True` 时才重试。默认只有只读工具可重试；写工具即使抛出瞬时异常也只执行一次。每次重试都计入 `max_tool_calls`。超时不重试。
- **预算**：`max_steps`、`max_tool_calls`、`max_seconds`、`max_tokens`。超限时整个 run 以 `budget_exhausted` 结束，`trace` 中记录触发的资源与上限，`usage` 给出实际消耗。
- **错误回传**：策略拒绝、参数不合法、重试耗尽和未知工具都会作为 `Observation(error_code=...)` 返回给 planner，不直接抛出异常。
- **审计轨迹**：事件包含 `seq`、UTC `ts`、`run_id`、`kind`，覆盖 `run_started`、`tool_call_requested`、`tool_attempt`、`tool_error`、`approval_requested`、`approval_resolved`、`tool_result`、`observation`、`budget_exhausted`、`planner_error`、`run_finished`。长字符串截断到 500 字符，密钥类字段与 `Bearer` token 会递归脱敏，`TraceRecorder.write_jsonl()` 可追加写文件。

## 示例：尽调资料核查助手

[`examples/due_diligence_demo.py`](examples/due_diligence_demo.py) 使用虚构公司「星河精密」、6 条本地合成证据、2 个财务指标和一个模拟不稳定的外部登记查询，演示上述机制：

1. 3 次 `search_evidence` 和 1 次 `get_financial_ratio`（只读），返回结果带 `EV-02`、`FIN-01` 等证据编号；
2. `query_registry` 前两次抛出 `TransientToolError`，第 3 次成功，`trace` 中记录 2 条 `tool_error` 和 3 条 `tool_attempt`；
3. 生成带编号的尽调摘要，然后调用 `send_memo`（`SIDE_EFFECT`），触发审批；
4. 默认审批拒绝：`approval_denied`，outbox 为 0，运行状态仍为 `completed`，回答中注明未发送；
5. 使用 `--approve-send` 时审批通过：`send_memo` 执行一次，outbox 为 1，`message_id=MSG-001`。

实际输出摘要：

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
  policy.py     Policy / ApprovalRequest / Budget
  registry.py   Tool / ToolRegistry / 参数校验
  runtime.py    GuardedAgent：同步主循环与 _execute 检查链路
  async_runtime.py  AsyncGuardedAgent：异步主循环、每工具超时、任务取消与 daemon 线程
  trace.py      redact / TraceRecorder（JSONL 导出）
  planners.py   JsonLLMPlanner
examples/due_diligence_demo.py
examples/async_timeout_demo.py
tests/          37 个测试
```

## 测试覆盖

- 注册表：工具名格式、重复注册、缺失或多余参数、非 dict 参数；
- 策略：未知工具、白名单、黑名单、`max_risk`、参数校验先于审批；
- 审批：无 handler、显式拒绝、handler 抛异常时均不执行工具；批准时执行一次；审批参数脱敏；
- 重试：瞬时错误指数退避后成功（`attempts=3`，sleep 序列 `[0.5, 1.0]`）、重试耗尽 `retries_exhausted`、非重试 `ToolError` 不重试、意外异常 `tool_exception` 不重试、写工具瞬时错误不重试；
- 预算：`max_steps`、`max_tool_calls`（重试也计数）、`max_seconds`（假时钟推进）、`max_tokens`；
- 异步运行时：协程与同步工具混用、async planner、async 审批器（批准/异常时关闭）、超时取消与 `finally` 清理、超时不重试、单工具超时覆盖默认值、阻塞线程超时后 run 立即继续、带退避的异步重试、超时参数校验；
- 审计：脱敏、截断、JSONL 导出结构；
- planner：JSON 解析（含代码块包裹）、四种畸形回复、LLM 输出非法时返回 `planner_error`、拒绝后的 observation 回传。

## 设计说明与限制

- 策略检查放在代码层而非提示词中。提示词无法可靠约束模型行为，权限、预算和审批需要由运行时强制执行。
- 写操作默认不自动重试。对于可能已成功但响应超时的写调用，重试会带来重复副作用；需要重试时应显式设置 `retryable=True` 并配合幂等键（本库未内置幂等键存储）。
- 同步 `GuardedAgent` 的 `max_seconds` 只在步骤与尝试前检查，无法抢占式中断阻塞中的工具。需要单次调用级期限时使用 `AsyncGuardedAgent`：协程工具会被真正取消并清理；同步工具运行在 daemon 线程中，超时后 run 继续但线程无法被 Python 强制终止，需要强隔离时请用子进程运行工具。
- 审批目前是同步回调，未实现持久化审批队列、审批超时与多级审批。
- 未实现：跨进程或分布式预算、断点续跑与状态持久化、同步工具的强制终止（需子进程隔离）、真实 LLM 的端到端评测、工具输出内容的安全过滤（如间接 prompt injection）。`JsonLLMPlanner` 只做 JSON 结构和动作类型校验，不判断模型选择的工具是否合理。
- 后续计划：幂等键存储、同步工具的子进程隔离、OpenTelemetry 导出、审批控制台、LangGraph 节点包装。

## License

[MIT](LICENSE) © 2026 Chenglin Du
