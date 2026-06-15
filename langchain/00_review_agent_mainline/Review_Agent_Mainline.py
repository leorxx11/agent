# -*- coding: utf-8 -*-
"""
================================================================================
 LangChain Agent 主线复习：把 01~12 重新串成一个实战应用
================================================================================
这个文件不再按 API 零散复习，而是围绕一个业务目标组织：

  做一个“岗位知识库 + 候选人筛选 + 面试安排”的 Agent 助手。

核心判断：
  - 模型、Prompt、Parser、Embedding、RAG、MCP 都不是最终目的。
  - 它们是 Agent 的能力组件。
  - Agent 是最终编排层，负责理解目标、选择工具、检索知识、执行动作、生成答案。

运行前：
  .env 中需要：
    DEEPSEEK_API_KEY=sk-xxxx
    siliconflow_api_key=sk-xxxx
    或 SILICONFLOW_API_KEY=sk-xxxx

运行：
  .venv/bin/python langchain/00_review_agent_mainline/Review_Agent_Mainline.py

主线 demo：
  demo01_contract_first                 结构化契约：把用户需求整理成可执行意图
  demo02_tools_as_capabilities          工具：把业务动作封装给 Agent 用
  demo03_rag_as_search_tool             RAG：知识库不是主角，检索工具才是 Agent 能力
  demo04_single_agent_orchestrates_all  单 Agent：统一调度 RAG + 业务工具
  demo05_mcp_exposes_capabilities       MCP：把已有能力服务化
  demo06_split_agents_when_needed       多 Agent：只有职责变复杂时才拆
================================================================================
"""

import asyncio
import os
from typing import Any

from dotenv import load_dotenv
from loguru import logger
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv(encoding="utf-8")

SILICONFLOW_BASE_URL = os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")
SILICONFLOW_EMBED_MODEL = os.getenv("SILICONFLOW_EMBED_MODEL", "Qwen/Qwen3-Embedding-8B")


def env_value(*names: str) -> str | None:
    """兼容 .env 里大小写不同的 key。"""
    for name in names:
        value = os.getenv(name)
        if value and value.strip():
            return value.strip()

    normalized = {key.lower(): value for key, value in os.environ.items()}
    for name in names:
        value = normalized.get(name.lower())
        if value and value.strip():
            return value.strip()
    return None


def get_chat_model(temperature: float = 0.0):
    """聊天模型统一入口。"""
    api_key = env_value("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("请先配置 DEEPSEEK_API_KEY")

    return init_chat_model(
        model="deepseek-v4-flash",
        model_provider="deepseek",
        api_key=api_key,
        temperature=temperature,
    )


def get_embeddings() -> OpenAIEmbeddings:
    """Embedding 统一入口，使用硅基流动 Qwen3-Embedding-8B。"""
    api_key = env_value("SILICONFLOW_API_KEY", "siliconflow_api_key")
    if not api_key:
        raise RuntimeError("请先配置 SILICONFLOW_API_KEY 或 siliconflow_api_key")

    return OpenAIEmbeddings(
        model=SILICONFLOW_EMBED_MODEL,
        api_key=api_key,
        base_url=SILICONFLOW_BASE_URL,
        tiktoken_enabled=False,
        check_embedding_ctx_length=False,
    )


# ==============================================================================
# 业务数据：后面所有 demo 都围绕这一个场景，不再分散
# ==============================================================================
KNOWLEDGE_DOCS = [
    Document(
        page_content=(
            "岗位代码 00000 表示 Java 工程师。核心要求是 Java 基础、Spring Boot、"
            "数据库、接口设计、线上问题排查。"
        ),
        metadata={"kind": "role", "role_code": "00000"},
    ),
    Document(
        page_content=(
            "岗位代码 A0001 表示大模型应用开发工程师。核心要求是 LangChain、Agent、"
            "RAG、工具调用、Prompt 设计、向量检索和基本后端工程能力。"
        ),
        metadata={"kind": "role", "role_code": "A0001"},
    ),
    Document(
        page_content=(
            "Agent 是 LangChain 后半段的主线。模型、Prompt、Parser、Embedding、"
            "RAG、MCP 都应被看作 Agent 的能力组件，而不是独立目的。"
        ),
        metadata={"kind": "principle", "role_code": "agent"},
    ),
    Document(
        page_content=(
            "RAG 的合理定位是给 Agent 提供 search_knowledge_base 工具。"
            "文档加载、切分、Embedding、向量库是检索工具的内部实现。"
        ),
        metadata={"kind": "principle", "role_code": "rag"},
    ),
    Document(
        page_content=(
            "MCP 的合理定位是把已有工具、资源、提示词服务化，让外部客户端可以发现并调用。"
            "MCP 不应该和 Agent 工具调用重复学习，而应该作为工具服务化层。"
        ),
        metadata={"kind": "principle", "role_code": "mcp"},
    ),
]


CANDIDATES = [
    {
        "id": "C001",
        "name": "王明",
        "target_role": "A0001",
        "score": 94,
        "skills": ["LangChain", "Agent", "RAG", "FastAPI"],
    },
    {
        "id": "C002",
        "name": "李华",
        "target_role": "A0001",
        "score": 88,
        "skills": ["Prompt", "Embedding", "Python", "Redis"],
    },
    {
        "id": "C003",
        "name": "赵强",
        "target_role": "00000",
        "score": 91,
        "skills": ["Java", "Spring Boot", "MySQL", "Docker"],
    },
    {
        "id": "C004",
        "name": "陈静",
        "target_role": "A0001",
        "score": 79,
        "skills": ["Python", "Flask", "基础 Prompt"],
    },
]


INTERVIEW_SLOTS: dict[str, dict[str, str]] = {}


# ==============================================================================
# demo01：结构化契约
# ==============================================================================
class HiringIntent(BaseModel):
    """把用户的一句话整理成 Agent 可以执行的任务契约。"""

    role_code: str = Field(description="岗位代码，例如 A0001 或 00000")
    role_name: str = Field(description="岗位名称")
    must_search_knowledge: bool = Field(description="是否必须先查知识库")
    must_select_candidates: bool = Field(description="是否需要筛选候选人")
    must_schedule_interview: bool = Field(description="是否需要安排面试")
    final_answer_style: str = Field(description="最终回复风格，例如 简洁、详细、表格")


def demo01_contract_first():
    """
    结构化输出不是单独刷 Parser。
    它的价值是把自然语言需求变成稳定的业务契约，后面 Agent 按这个契约执行。
    """
    logger.info("demo01：结构化契约，把用户需求整理成 Agent 任务")

    parser = PydanticOutputParser(pydantic_object=HiringIntent)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "你是招聘业务分析器。请把用户需求整理成结构化 JSON。\n"
            "{format_instructions}",
        ),
        ("human", "{request}"),
    ])
    chain = prompt.partial(format_instructions=parser.get_format_instructions()) | get_chat_model() | parser

    intent = chain.invoke({
        "request": (
            "帮我查 A0001 是什么岗位，筛选合适候选人，"
            "并给最合适的人安排 2026-06-10 15:00 的面试，最后用表格回复。"
        )
    })
    logger.info("结构化意图 => " + intent.model_dump_json(ensure_ascii=False, indent=2))


# ==============================================================================
# demo02：工具即能力
# ==============================================================================
class CandidateSearchArgs(BaseModel):
    role_code: str = Field(description="岗位代码，例如 A0001 或 00000")
    min_score: int = Field(default=85, description="最低匹配分")


@tool(args_schema=CandidateSearchArgs)
def select_candidates(role_code: str, min_score: int = 85) -> str:
    """按岗位代码和最低分筛选候选人，并按分数从高到低返回。"""
    matched = [
        item
        for item in CANDIDATES
        if item["target_role"] == role_code and item["score"] >= min_score
    ]
    matched.sort(key=lambda item: item["score"], reverse=True)

    if not matched:
        return f"没有找到 role_code={role_code} 且 score>={min_score} 的候选人。"

    return "\n".join(
        f"{item['id']} | {item['name']} | {item['target_role']} | "
        f"score={item['score']} | skills={','.join(item['skills'])}"
        for item in matched
    )


class InterviewArgs(BaseModel):
    candidate_id: str = Field(description="候选人 ID，例如 C001")
    date: str = Field(description="面试日期，格式 YYYY-MM-DD")
    time: str = Field(description="面试时间，格式 HH:MM")


@tool(args_schema=InterviewArgs)
def schedule_interview(candidate_id: str, date: str, time: str) -> str:
    """给候选人安排面试。"""
    candidate = next((item for item in CANDIDATES if item["id"] == candidate_id), None)
    if not candidate:
        return f"未找到候选人 {candidate_id}。"

    INTERVIEW_SLOTS[candidate_id] = {"date": date, "time": time}
    return f"已为 {candidate['name']}({candidate_id}) 安排 {date} {time} 面试。"


def demo02_tools_as_capabilities():
    """
    工具是 Agent 能执行动作的边界。
    重点不是 bind_tools 的底层解析，而是工具名、参数 schema、docstring 是否清楚。
    """
    logger.info("demo02：工具即能力，业务动作封装成 @tool")
    logger.info(f"select_candidates schema => {select_candidates.args}")
    logger.info(select_candidates.invoke({"role_code": "A0001", "min_score": 85}))
    logger.info(schedule_interview.invoke({"candidate_id": "C001", "date": "2026-06-10", "time": "15:00"}))


# ==============================================================================
# demo03：RAG 是 Agent 的检索工具
# ==============================================================================
def format_docs(docs: list[Document]) -> str:
    """把检索到的 Document 转成 Agent 可读文本。"""
    return "\n\n".join(
        f"[{doc.metadata.get('kind')}/{doc.metadata.get('role_code')}] {doc.page_content}"
        for doc in docs
    )


def build_knowledge_retriever():
    """RAG 内部实现：切分、Embedding、内存向量库、Retriever。"""
    splitter = RecursiveCharacterTextSplitter(chunk_size=120, chunk_overlap=20)
    chunks = splitter.split_documents(KNOWLEDGE_DOCS)
    vector_store = InMemoryVectorStore.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
    )
    return vector_store.as_retriever(search_kwargs={"k": 3})


def build_knowledge_tool():
    """把 RAG 检索封装成 Agent 工具。"""
    retriever = build_knowledge_retriever()

    @tool
    def search_knowledge_base(question: str) -> str:
        """检索岗位知识库和 LangChain 学习主线，用于回答岗位含义、能力要求和架构原则。"""
        return format_docs(retriever.invoke(question))

    return search_knowledge_base


def demo03_rag_as_search_tool():
    """
    RAG 不再单独做大篇幅复习。
    主线只关心：它能不能变成 Agent 可调用的 search_knowledge_base 工具。
    """
    logger.info("demo03：RAG 降级为 Agent 的检索工具")
    search_knowledge_base = build_knowledge_tool()
    logger.info(search_knowledge_base.invoke({"question": "A0001 是什么岗位？Agent 和 RAG 应该怎么定位？"}))


# ==============================================================================
# demo04：单 Agent 统一编排
# ==============================================================================
def print_agent_trace(result: dict[str, Any]):
    """打印 Agent 工具调用轨迹。"""
    for msg in result.get("messages", []):
        msg_type = msg.__class__.__name__
        tool_calls = getattr(msg, "tool_calls", None)
        content = getattr(msg, "content", None)

        if msg_type == "AIMessage" and tool_calls:
            logger.info("AIMessage 工具调用：")
            for call in tool_calls:
                logger.info(f"  {call['name']}({call['args']})")
        elif msg_type == "ToolMessage":
            logger.info(f"ToolMessage 观察结果：{content}")
        elif msg_type == "AIMessage" and content:
            logger.info(f"AIMessage 最终回答：{content}")


def build_hiring_agent():
    """构建单 Agent：同时拥有知识检索和业务执行能力。"""
    search_knowledge_base = build_knowledge_tool()
    return create_agent(
        model=get_chat_model(),
        tools=[search_knowledge_base, select_candidates, schedule_interview],
        system_prompt=(
            "你是招聘 Agent。处理请求时遵循："
            "1. 遇到岗位代码或学习路线问题，先调用 search_knowledge_base；"
            "2. 需要筛选候选人时调用 select_candidates；"
            "3. 需要安排面试时调用 schedule_interview；"
            "4. 最终回答只依据工具结果，不编造数据库外的信息；"
            "5. 日期必须使用用户给出的绝对日期；"
            "6. 最终回答不要使用 emoji 或装饰性图标，保持工程复习风格。"
        ),
    )


def demo04_single_agent_orchestrates_all():
    """
    这是主线核心：单 Agent 编排所有组件。
    Prompt、RAG、工具都退到能力层，Agent 负责调度。
    """
    logger.info("demo04：单 Agent 统一调度 RAG + 业务工具")
    agent = build_hiring_agent()
    result = agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": (
                    "A0001 是什么岗位？请先查知识库，再筛选分数不低于 85 的候选人，"
                    "并给最合适的人安排 2026-06-10 15:00 的面试。最后用简短表格总结。"
                ),
            }
        ]
    })
    print_agent_trace(result)


# ==============================================================================
# demo05：MCP 是能力服务化
# ==============================================================================
async def run_mcp_demo():
    """不启动阻塞服务，只演示把能力注册到 MCP。"""
    mcp = FastMCP("HiringAgentCapabilities")

    @mcp.tool()
    def role_name(role_code: str) -> str:
        """根据岗位代码返回岗位名称。"""
        names = {"00000": "Java 工程师", "A0001": "大模型应用开发工程师"}
        return names.get(role_code, "未知岗位")

    @mcp.resource("hiring://agent-mainline")
    def mainline_resource() -> str:
        return "contract -> tools -> rag_tool -> single_agent -> mcp -> multi_agent"

    @mcp.prompt()
    def hiring_prompt(role_code: str) -> str:
        return f"请先解释 {role_code} 的岗位含义，再筛选候选人并安排面试。"

    tools = await mcp.list_tools()
    content_blocks, structured = await mcp.call_tool("role_name", {"role_code": "A0001"})

    logger.info("MCP 已注册工具 => " + ", ".join(item.name for item in tools))
    logger.info(f"MCP 工具调用结构化结果 => {structured}")
    logger.info(f"MCP 工具调用文本结果 => {content_blocks[0].text}")
    logger.info("MCP resource/prompt 已注册：hiring://agent-mainline / hiring_prompt(role_code)")


def demo05_mcp_exposes_capabilities():
    """
    MCP 的位置：不是重复学一套工具调用，而是把已有能力服务化。
    """
    logger.info("demo05：MCP 把已有能力服务化")
    asyncio.run(run_mcp_demo())


# ==============================================================================
# demo06：复杂了再拆多 Agent
# ==============================================================================
def demo06_split_agents_when_needed():
    """
    多 Agent 不是默认起点。
    只有当单 Agent 的职责变成多个稳定岗位时，再拆成 specialist + coordinator。
    这里用 RunnableLambda 模拟两个专属 Agent，展示边界，而不是重复调用大模型。
    """
    logger.info("demo06：职责复杂时再拆多 Agent")

    search_knowledge_base = build_knowledge_tool()

    knowledge_agent = RunnableLambda(
        lambda question: search_knowledge_base.invoke({"question": question})
    )
    recruiting_agent = RunnableLambda(
        lambda role_code: select_candidates.invoke({"role_code": role_code, "min_score": 85})
    )
    scheduling_agent = RunnableLambda(
        lambda candidate_id: schedule_interview.invoke(
            {"candidate_id": candidate_id, "date": "2026-06-10", "time": "15:00"}
        )
    )

    def coordinator(_: dict) -> str:
        knowledge = knowledge_agent.invoke("A0001 是什么岗位？")
        candidates = recruiting_agent.invoke("A0001")
        top_candidate_id = candidates.split("|", maxsplit=1)[0].strip()
        schedule_result = scheduling_agent.invoke(top_candidate_id)
        return "\n\n".join([
            "多 Agent 协作结果：",
            "知识 Agent：\n" + knowledge,
            "招聘 Agent：\n" + candidates,
            "排期 Agent：\n" + schedule_result,
        ])

    coordinator_agent = RunnableLambda(coordinator)
    logger.info(coordinator_agent.invoke({"request": "处理 A0001 招聘流程"}))


def main():
    demos = [
        demo01_contract_first,
        demo02_tools_as_capabilities,
        demo03_rag_as_search_tool,
        demo04_single_agent_orchestrates_all,
        demo05_mcp_exposes_capabilities,
        demo06_split_agents_when_needed,
    ]
    for demo in demos:
        print("\n" + "=" * 70)
        try:
            demo()
        except Exception as exc:
            logger.error(f"{demo.__name__} 运行出错：{type(exc).__name__}: {exc}")

    print("\n" + "=" * 70)
    logger.success("Agent 主线复习示例运行完毕")


if __name__ == "__main__":
    main()
