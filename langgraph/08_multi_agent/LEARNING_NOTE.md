# LangGraph 多 Agent 协作学习笔记

> 涵盖两种多 Agent 模式：Handoff（握手移交）和 Supervisor（主管调度），以及各自的适用边界。

---

## 一、前置认知：Agent 的本质

```python
from langchain.agents import create_agent

agent = create_agent(model=llm, tools=[get_weather])
print(type(agent))  # <class 'langgraph.graph.state.CompiledStateGraph'>
```

**Agent 就是一个编译好的 StateGraph**，内部封装了 LLM + tools + ReAct 循环。既然它是 Graph，就能被另一个 Graph 当作节点使用——这就是多 Agent 协作的基础。

---

## 二、Handoff 模式（对等移交）

### 核心思想

不设中央调度者，Agent 之间通过 handoff 工具**直接互相移交**任务。路由决定权在子 Agent 的 LLM 手里。

### 架构

```
┌─────────── 多 Agent Graph ──────────┐
│  START → flight_assistant ◄────────┐│
│              │    transfer_to_hotel ││
│              ▼                      ││
│          hotel_assistant ───────────┘│
│              │    transfer_to_flight │
│              ▼                       │
│             END                      │
└──────────────────────────────────────┘
```

- **没有边连接 Agent 之间**，拓扑是静态的，路由是动态的（靠 `Command + Send`）
- 每个 Agent 持有指向其他 Agent 的 handoff 工具

### 核心机制：`Command` + `Send`

```python
from langgraph.types import Command, Send

# Send: 声明"把这份 state 发给节点 X"
Send(agent_name, agent_input)

# Command: 声明"父图请执行这个路由"
Command(goto=[Send(agent_name, agent_input)], graph=Command.PARENT)
```

`Command.PARENT` 表示路由指令抛回父图层面执行，不在当前子图内部处理。

### Handoff 工具工厂

```python
def create_task_description_handoff_tool(*, agent_name: str, description: str = None):
    @tool(name=f"transfer_to_{agent_name}", description=description)
    def handoff_tool(
        task_description: Annotated[str, "下一个 Agent 应该做什么"],  # LLM 填写
        state: Annotated[MessagesState, InjectedState],               # 运行时自动注入
    ) -> Command:
        agent_input = {
            **state,
            "messages": [{"role": "user", "content": task_description}],  # 精简消息
        }
        return Command(goto=[Send(agent_name, agent_input)], graph=Command.PARENT)
    return handoff_tool
```

关键设计：
- `task_description`：LLM 生成的自然语言任务描述，让下一个 Agent 知道要做什么
- `InjectedState`：运行时自动注入当前状态，LLM 不需要填
- 传给下一个 Agent 的 messages **只保留任务描述**，不携带历史垃圾

### 子 Agent 配置

```python
flight_assistant = create_agent(
    model=model,
    tools=[book_flight, transfer_to_hotel_assistant],  # 自己的工具 + 指向其他 Agent 的 handoff
    name="flight_assistant",
)
hotel_assistant = create_agent(
    model=model,
    tools=[book_hotel, transfer_to_flight_assistant],  # 同理
    name="hotel_assistant",
)
```

### 父图：极简拓扑

```python
multi_agent_graph = (
    StateGraph(MessagesState)
    .add_node(flight_assistant)
    .add_node(hotel_assistant)
    .add_edge(START, "flight_assistant")
    .compile()
)
```

只注册节点 + 指定入口，不连 Agent 之间的边。

### Handoff 的致命缺陷

**N 个 Agent → 每个持有 N-1 个 handoff 工具 → O(N²) 工具污染。**

| Agent 数量 | 每个 Agent 的工具中 handoff 占比 | 系统总 handoff 数 |
|-----------|-------------------------------|------------------|
| 2 | 50% | 2 |
| 5 | 80% | 20 |
| 10 | 90% | 90 |

后果：
- LLM 在大量长得一模一样的 handoff 工具中选，容易选错
- 加新 Agent 要改所有已有 Agent 的工具列表
- ping-pong 问题：A → B → A → B 无限循环

---

## 三、Supervisor 模式（中心调度）

### 核心思想

引入一个**主管 Agent（Supervisor）**统一调度，子 Agent 之间互不知道对方的存在。Supervisor 是一个 LLM Agent，它的"工具"就是其他 Agent。

### 架构

```
                 ┌──────────────┐
                 │  Supervisor  │ ← LLM Agent，工具是子 Agent
                 └──┬───┬───┬──┘
                    │   │   │
                    ▼   ▼   ▼
              ┌────┐ ┌────┐ ┌────┐
              │ A  │ │ B  │ │ C  │ ← 只管自己的业务工具，互不感知
              └────┘ └────┘ └────┘
```

### 核心 API

```python
from langgraph_supervisor import create_supervisor

supervisor = create_supervisor(
    agents=[flight_assistant, hotel_assistant],
    model=model,
    prompt="你是调度主管，负责分配任务、汇总结果..."
).compile()
```

依赖安装：`pip install langgraph-supervisor`

### 子 Agent：极简，零耦合

```python
flight_assistant = create_agent(
    model=model,
    tools=[book_flight],  # 只有自己的业务工具，没有任何 handoff
    name="flight_assistant",
)
hotel_assistant = create_agent(
    model=model,
    tools=[book_hotel],
    name="hotel_assistant",
)
```

**加新 Agent 不需要改动已有 Agent。** 只需在 Supervisor 的 `agents=[...]` 里加一项。

### 运行时流程

```
用户: "订机票 + 酒店"

① Supervisor LLM 推理 → 决定调 flight_assistant
② flight_assistant 执行 → 调 book_flight → 返回结果
③ Supervisor LLM 推理 → 决定调 hotel_assistant
④ hotel_assistant 执行 → 调 book_hotel → 返回结果
⑤ Supervisor LLM 推理 → 两个都完成 → 汇总输出 → END
```

每次 Supervisor 决定调谁，都是一次 LLM 调用。**n 个子任务 → 至少 2n+1 次 LLM 调用。**

### Supervisor 的代价

- **延迟增加**：每调度一次多一层 LLM 调用
- **成本增加**：Supervisor 的 LLM 是额外开销
- **prompt 敏感**：Supervisor 的行为严重依赖 prompt 质量
- **数据中转**：子 Agent A 的结果要传给 B，必须 A → Supervisor → B

---

## 四、两种模式对比

| | Handoff | Supervisor |
|---|---|---|
| 路由决策者 | 子 Agent 的 LLM | Supervisor 的 LLM |
| Agent 耦合 | 高（互相持有 handoff） | 无（互不知道对方存在） |
| 工具污染 | 有（O(N²) handoff） | 无 |
| 扩展加新 Agent | 改所有老 Agent | 只改 Supervisor 一行 |
| 延迟 | 低 | 高（多一层 LLM） |
| 额外依赖 | 无 | `langgraph-supervisor` |
| 最佳规模 | 2-3 个 Agent | 3+ 个 Agent |
| 父图复杂度 | 几乎为零 | 几乎为零（`create_supervisor` 封装） |
| Prompt 工作量 | 少（工具名即指令） | 多（Supervisor prompt 要写清楚） |

---

## 五、深度反思：什么时候真的需要多 Agent？

### 当前教程例子的诚实评价

**订机票 + 订酒店，用 Supervisor 是杀鸡用牛刀。** 最优方案是单 Agent + 两个工具：

```python
agent = create_agent(model=model, tools=[book_flight, book_hotel])
agent.invoke({"messages": [{"role": "user", "content": "帮我订机票和酒店"}]})
```

更简单、更快、更便宜。**教程用简单例子讲复杂 API，是为了降低理解门槛，不意味着这个例子需要这个方案。**

### Supervisor 的真正用武之地

Supervisor 解决的核心问题不是"工具多"，而是**上下文隔离**：

1. **每个子任务需要大量领域知识**（prompt 上千字）：签证法 30 页、税法条款、翻译术语库——全塞进一个 Agent 的 prompt 会互相干扰
2. **不同任务用不同模型**：强模型做复杂推理，便宜模型做简单任务，Supervisor 用便宜的
3. **子任务本身是多步推理**（Agent 内部的 ReAct 循环）：子 Agent 的推理过程不应该污染主 Agent 上下文
4. **多团队独立维护**：组织边界 = 代码边界，各自迭代不互相阻塞

### 单 Agent + MCP 是更好的替代方案吗？

对于**大部分业务场景**，是的：

```
单 Agent + MCP:
┌─────────────────────────────────┐
│  单 Agent（model + prompt）      │
│  ├── MCP-A（团队A：机票工具）     │  ← 独立部署，自动发现
│  ├── MCP-B（团队B：酒店工具）     │
│  └── MCP-C（团队C：签证工具）     │
└─────────────────────────────────┘

优势：无路由中转、工具自动发现、团队独立维护、无需额外 LLM 调用
局限：所有工具的上下文在同一个 LLM 推理空间内，领域知识无法隔离
```

| 方案 | 适用场景 |
|------|---------|
| 单 Agent + 工具 | 工具少（<10）、流程简单、不需要大量领域知识 |
| 单 Agent + MCP | 工具多但推理简单、多团队但不需要上下文隔离 |
| Supervisor + 子 Agent | 每个子任务需要隔离的领域知识 + 独立 LLM 推理 |
| Handoff | 2-3 个 Agent、固定流程、追求最低延迟 |

---

## 六、关键 API 速查

```python
# === Handoff ===
from langgraph.types import Command, Send
from langgraph.prebuilt.tool_node import InjectedState

Command(goto=[Send("target_agent", state)], graph=Command.PARENT)

# === Supervisor ===
from langgraph_supervisor import create_supervisor

create_supervisor(agents=[...], model=..., prompt="...").compile()

# === 单 Agent（基线） ===
from langchain.agents import create_agent

create_agent(model=..., tools=[...], name="...")
```

---

## 七、选型决策树

```
需要多 Agent 吗？
│
├─ 工具 < 10，流程简单
│  → 单 Agent + 工具 ✅
│
├─ 工具多但推理简单，多团队维护
│  → 单 Agent + MCP ✅
│
├─ 每个子任务需要大量特定领域知识（prompt 很长）
│  → Supervisor ✅
│
├─ 不同子任务需要不同模型
│  → Supervisor ✅
│
├─ 2-3 个 Agent，固定流程，追求最低延迟
│  → Handoff ✅
│
└─ Agent 数量 > 3
   → Supervisor ✅（Handoff 的工具污染不可接受）
```
