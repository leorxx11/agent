# LangGraph 高级特性学习笔记

> 涵盖 LangGraph 四大高级特性：状态持久化、流式输出、子图、时间旅行。

---

## 一、状态持久化（state_persistence/）

### 核心概念

LangGraph 通过 **Checkpointer（检查点保存器）** 实现状态持久化。每次图执行到一个节点后，自动保存一个检查点快照。核心接口是 `BaseCheckpointSaver`。

### 关键用法

```python
# 编译时注入 checkpointer
graph = builder.compile(checkpointer=InMemorySaver())

# 通过 thread_id 区分不同会话
config = {"configurable": {"thread_id": "user-001"}}

# 执行
result = app.invoke(initial_state, config)

# 查看当前状态
saved_state = app.get_state(config)

# 查看历史所有检查点
history = app.get_state_history(config)

# 恢复执行（工作流已结束则直接返回最终结果）
result2 = app.invoke(None, config)
```

### 三种实现

| 实现 | 库 | 适用场景 |
|------|-----|---------|
| `InMemorySaver` | 内置 `langgraph-checkpoint` | 本地测试，程序关闭即丢失 |
| `SqliteSaver` | `langgraph-checkpoint-sqlite` | 本地持久化实验 |
| `PostgresSaver` | `langgraph-checkpoint-postgres` | 生产环境 |

### 关键细节

- `operator.add` 作为 reducer：新返回值与旧状态**拼接**而非覆盖
- `get_state_history(config)` 返回从最早到最晚的检查点列表
- 同一个 `thread_id` 的多次 `invoke`，状态会累积（因为 add reducer）
- Agent 也可以直接用 `create_agent(model=llm, checkpointer=checkpointer)` 注入，实现多轮对话记忆

---

## 二、流式输出（streaming/）

### 四种 Stream Mode

| Mode | 输出内容 | 使用场景 |
|------|---------|---------|
| `updates` | 每步的**增量更新** | 只看每个节点改了什么 |
| `values` | 每步的**完整状态** | 需要每一步的全量快照 |
| `messages` | LLM 输出的 **token 流** | 打字机效果逐字输出 |
| `custom` | 节点内**自定义数据** | 进度条、状态通知 |

### updates vs values 对比

```python
# updates: 只返回每个节点的变更部分
for chunk in graph.stream(inputs, stream_mode="updates"):
    print(chunk)
# 输出: {'refine_topic': {'topic': 'ice cream and cats'}}
#       {'generate_joke': {'joke': 'This is a joke about ice cream and cats'}}

# values: 返回每一步后的完整状态
for chunk in graph.stream(inputs, stream_mode="values"):
    print(chunk)
# 输出: {'topic': 'ice cream and cats', 'joke': ''}         ← 第一步后
#       {'topic': 'ice cream and cats', 'joke': 'This is...'} ← 第二步后
```

关键区别：`values` 第一个 chunk 也会包含第一个节点执行后的完整状态；`updates` 每个 chunk 的 key 是节点名，value 是该节点的返回字典。

### messages 模式（LLM token 流）

```python
# 返回值是 (message_chunk, metadata) 元组
for chunk, meta_data in graph.stream(inputs, stream_mode="messages"):
    print(chunk.content, end="")  # 逐 token 打印，实现打字机效果
```

- `message_chunk`：LLM 输出的 token 片段
- `metadata`：包含节点名、LLM 调用详情的字典

### custom 模式（自定义数据推送）

```python
from langgraph.config import get_stream_writer

def node(state):
    writer = get_stream_writer()       # 获取流写入器
    writer({"progress": "步骤1完成"})   # 实时推送自定义数据
    writer({"status": "running"})
    return {"answer": "结果"}

# 消费端
for chunk in graph.stream(inputs, stream_mode="custom"):
    print(chunk)  # {'progress': '步骤1完成'} ...
```

### 多模式组合

```python
# 同时使用多种模式，返回值变成 (mode, chunk) 元组
for mode, chunk in graph.stream(inputs, stream_mode=["values", "updates", "custom"]):
    print(f"[{mode}]: {chunk}")
```

---

## 三、子图（subgraph/）

### 核心概念

把一个已编译的 Graph 作为另一个 Graph 的节点使用。适用于多 Agent 系统、模块化工作流。

### 三种模式

| 模式 | 父子 State 关系 | 调用方式 | 文件 |
|------|----------------|---------|------|
| **入门** | 完全相同 | `add_node("x", subgraph)` | SubGraphHello.py |
| **进阶** | 有交集字段 | `add_node("x", subgraph)` | SubGraphSimple.py |
| **高级** | 完全不同 | 代理节点内手动 `invoke` | SubGraphPro.py |

### 入门模式要点

- 父子图共享同一个 State 定义
- `add` reducer 会导致状态**拼接**而非覆盖，同一字段可能重复出现
- 子图调用时触发**两次状态合并**：子图内部一次 + 主图一次

### 进阶模式要点

- 父子图 State 有**共享字段**（交集）和**私有字段**（各自独有）
- 共享字段自动透传，私有字段在父图中自动过滤
- 适合子图有中间计算数据、但父图不需要关心的场景

### 高级模式（代理节点）要点

- 父子图 State **零交集**（模拟不同团队独立开发）
- 不在父图中注册子图为节点，而是在代理函数内手动调用
- 代理节点负责三步转换：
  1. **父 → 子**：将父图字段翻译成子图输入
  2. **调用子图**：`compiled_subgraph.invoke(subgraph_input)`
  3. **子 → 父**：将子图输出映射回父图字段
- 优势：完全解耦，任意结构的父子图都能对接

---

## 四、时间旅行（time_travel/）

### 核心概念

利用检查点机制，从历史任意中间状态恢复并重新执行，实现"回溯 + 改道"。

### 四步操作

```python
# 1. 执行图，生成检查点
config = {"configurable": {"thread_id": str(uuid.uuid4())}}
result = graph.invoke({}, config)

# 2. 获取历史，找到目标检查点
history = list(graph.get_state_history(config))
target_state = history[2]  # 选中间某个状态

# 3. 可选：修改该检查点的状态（改道）
new_config = graph.update_state(
    target_state.config,
    values={"character": "一只会飞的龙"}  # 改变角色
)

# 4. 从检查点恢复执行（invoke 传 None）
story2 = graph.invoke(None, new_config)
```

### 关键点

- `get_state_history` 返回按时间排序的检查点列表（栈底最早，栈顶最新）
- 每个检查点记录：当前状态值（`values`）、下一个待执行节点（`next`）
- `update_state` 修改状态后，会生成新的检查点，返回新 config
- `invoke(None, config)` 中的 `None` 表示不传入新输入，从检查点继续执行
- 必须有 checkpointer 才能使用时间旅行

---

## 五、知识体系关系图

```
                      ┌─────────────────┐
                      │   Checkpointer  │  ← 基础设施
                      │ (状态检查点机制) │
                      └───────┬─────────┘
                              │
          ┌───────────────────┼───────────────────┐
          │                   │                   │
          ▼                   ▼                   ▼
  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐
  │  持久化       │   │  时间旅行     │   │  流式输出     │
  │  多轮对话     │   │  回溯+改道    │   │  实时监控     │
  └──────────────┘   └──────────────┘   └──────────────┘
          │                   │                   │
          └───────────────────┼───────────────────┘
                              │
                              ▼
                      ┌──────────────┐
                      │    子图       │  ← 上层组合模式
                      │  模块化编排    │
                      └──────────────┘
```

- **持久化**是时间旅行和子图的基础（子图需要状态透传，时间旅行需要检查点）
- **流式输出**是观测手段，可以叠加在上述任何特性之上
- **子图**是架构模式，让复杂工作流模块化、可复用

---

## 六、一句话总结

| 特性 | 一句话 |
|------|--------|
| 持久化 | `compile(checkpointer=...)` + `thread_id` = 状态不丢 |
| 流式 | 四种 mode（updates/values/messages/custom），可组合 |
| 子图 | Graph 当 Node 用，Pro 模式用代理节点解耦异构 State |
| 时间旅行 | 回历史检查点 → 改状态 → 重新执行 = 无限分支可能 |
