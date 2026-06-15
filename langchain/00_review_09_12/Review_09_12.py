# -*- coding: utf-8 -*-
"""
================================================================================
 LangChain 09~12 综合复习示例（Embedding 使用硅基流动 Qwen3-Embedding-8B）
================================================================================
本文件把第 09 课到第 12 课学过的核心知识点串成一个完整、可运行的程序，
方便你对照复习。每一段（demoXX）对应一类后半段知识点。

运行前：在项目根目录的 .env 中配置：
  siliconflow_api_key=sk-xxxx
  或 SILICONFLOW_API_KEY=sk-xxxx

可选：如果要运行 LLM / Agent 相关示例，还需要配置：
  DEEPSEEK_API_KEY=sk-xxxx

运行：
  .venv/bin/python langchain/00_review_09_12/Review_09_12.py

涉及到的知识点速览：
  第09课  Embedding       OpenAIEmbeddings / 硅基流动兼容接口 / 相似度计算
  第10课  RAG             Document / RecursiveCharacterTextSplitter / InMemoryVectorStore / Retriever / RAG 链
  第11课  MCP             FastMCP / tool / resource / prompt / 本地 call_tool
  第12课  Agent           create_agent / 工具调用 / ReAct 过程观察 / A2A 调度
  综合    RAG + Agent     把检索器封装成工具，让 Agent 自己查知识库

说明：
  - Embedding 固定使用硅基流动的 Qwen/Qwen3-Embedding-8B。
  - RAG 示例使用 InMemoryVectorStore，避免复习脚本依赖本机 Redis 服务。
  - Redis 相关原课程示例仍可单独看 09_embedding / 10_rag 目录。
================================================================================
"""

import asyncio
import os
from operator import itemgetter

import numpy as np
from dotenv import load_dotenv
from loguru import logger
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv(encoding="utf-8")

SILICONFLOW_BASE_URL = os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")
SILICONFLOW_EMBED_MODEL = os.getenv("SILICONFLOW_EMBED_MODEL", "Qwen/Qwen3-Embedding-8B")


def env_value(*names: str) -> str | None:
    """兼容大小写和 .env 里常见的 key 写法差异。"""
    for name in names:
        value = os.getenv(name)
        if value and value.strip():
            return value.strip()

    normalized = {key.strip().lower(): value for key, value in os.environ.items()}
    for name in names:
        value = normalized.get(name.strip().lower())
        if value and value.strip():
            return value.strip()
    return None


# ==============================================================================
# 通用：模型与 Embedding
# ==============================================================================
def get_embeddings() -> OpenAIEmbeddings:
    """
    返回硅基流动 Embedding 模型。

    硅基流动提供 OpenAI-compatible 接口，所以可以直接复用 langchain_openai.OpenAIEmbeddings。
    tiktoken_enabled=False 用来避免 LangChain 按 OpenAI 模型名做 token 编码映射。
    """
    api_key = env_value("SILICONFLOW_API_KEY", "siliconflow_api_key")
    if not api_key:
        raise RuntimeError("请先在 .env 中配置 SILICONFLOW_API_KEY 或 siliconflow_api_key")

    return OpenAIEmbeddings(
        model=SILICONFLOW_EMBED_MODEL,
        api_key=api_key,
        base_url=SILICONFLOW_BASE_URL,
        tiktoken_enabled=False,
        check_embedding_ctx_length=False,
    )


def get_chat_model(temperature: float = 0.0):
    """
    返回聊天模型，优先沿用前一个 review 的 DeepSeek。

    后半段复习只有 Embedding 被指定为硅基流动；Agent/RAG 生成阶段继续用聊天模型。
    """
    deepseek_key = env_value("DEEPSEEK_API_KEY")
    if not deepseek_key:
        raise RuntimeError("请先在 .env 中配置 DEEPSEEK_API_KEY，或只查看 Embedding/MCP 示例")

    return init_chat_model(
        model="deepseek-v4-flash",
        model_provider="deepseek",
        api_key=deepseek_key,
        temperature=temperature,
    )


# ==============================================================================
# 【第09课】Embedding：文本转向量 + 相似度计算
# ==============================================================================
def cosine_similarity(a: list[float], b: list[float]) -> float:
    """计算两个向量的余弦相似度。"""
    va = np.array(a)
    vb = np.array(b)
    denominator = np.linalg.norm(va) * np.linalg.norm(vb)
    if denominator == 0:
        return 0.0
    return float(np.dot(va, vb) / denominator)


def demo01_embedding_similarity():
    """【第09课】Embedding / embed_query / embed_documents / 余弦相似度"""
    logger.info("【第09课】Embedding：硅基流动 Qwen3-Embedding-8B")

    embeddings = get_embeddings()
    query = "用户想了解 LangChain 怎样做企业知识库问答"
    docs = [
        "RAG 会先检索知识库，再把相关上下文交给大模型生成答案。",
        "MCP 用统一协议把外部工具、资源和提示词暴露给模型应用。",
        "Agent 可以根据用户目标自主选择工具并多步执行任务。",
        "Redis 可以作为向量数据库保存文本向量并做相似度搜索。",
    ]

    query_vector = embeddings.embed_query(query)
    doc_vectors = embeddings.embed_documents(docs)

    logger.info(f"查询向量维度 => {len(query_vector)}")
    logger.info(f"文档向量数量 => {len(doc_vectors)}，单条维度 => {len(doc_vectors[0])}")

    ranked = sorted(
        (
            (cosine_similarity(query_vector, doc_vector), text)
            for text, doc_vector in zip(docs, doc_vectors)
        ),
        reverse=True,
        key=itemgetter(0),
    )

    logger.info("相似度 Top3：")
    for score, text in ranked[:3]:
        logger.info(f"{score:.4f} => {text}")


# ==============================================================================
# 【第10课】RAG：加载/切分/向量库/检索/生成
# ==============================================================================
def build_review_documents() -> list[Document]:
    """准备一组小型课程知识库，避免依赖外部文件和 Redis 服务。"""
    return [
        Document(
            page_content=(
                "第09课讲 Embedding。Embedding 会把文本转换为向量，常用于语义搜索、"
                "相似度计算、向量库召回和 RAG 检索。"
            ),
            metadata={"lesson": "09_embedding", "source": "review"},
        ),
        Document(
            page_content=(
                "第10课讲 RAG。典型流程是加载文档、切分文本、生成向量、写入向量库、"
                "根据用户问题检索相关片段，再把片段作为 context 交给 LLM 回答。"
            ),
            metadata={"lesson": "10_rag", "source": "review"},
        ),
        Document(
            page_content=(
                "课程内部约定：代码 00000 表示 Java 工程师岗位；代码 A0001 表示"
                "大模型应用开发岗位。回答这些代码含义时必须以课程资料为准。"
            ),
            metadata={"lesson": "10_rag", "source": "review"},
        ),
        Document(
            page_content=(
                "第11课讲 MCP。MCP 服务可以暴露 tool、resource、prompt，客户端可以"
                "通过统一协议发现和调用这些能力。"
            ),
            metadata={"lesson": "11_mcp", "source": "review"},
        ),
        Document(
            page_content=(
                "第12课讲 Agent。Agent 会结合模型推理和工具调用，常见流程是理解用户目标、"
                "选择工具、观察工具返回结果，并继续下一步直到形成答案。"
            ),
            metadata={"lesson": "12_agent", "source": "review"},
        ),
    ]


def build_retriever():
    """构建一个基于硅基流动 Embedding 的内存向量检索器。"""
    docs = build_review_documents()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=90, chunk_overlap=20)
    chunks = text_splitter.split_documents(docs)

    logger.info(f"原始 Document 数量 => {len(docs)}")
    logger.info(f"切分后 chunk 数量 => {len(chunks)}")

    vector_store = InMemoryVectorStore.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
    )
    return vector_store.as_retriever(search_kwargs={"k": 3})


def format_docs(docs: list[Document]) -> str:
    """把检索结果格式化成 prompt 里的 context。"""
    return "\n\n".join(
        f"[{doc.metadata.get('lesson', 'unknown')}] {doc.page_content}"
        for doc in docs
    )


def demo02_rag():
    """【第10课】Document / text splitter / vector store / retriever / RAG chain"""
    logger.info("【第10课】RAG：加载、切分、检索、生成")

    retriever = build_retriever()
    question = "00000 和 A0001 分别是什么意思？顺便说明这是哪一课的知识点。"
    retrieved_docs = retriever.invoke(question)

    logger.info("检索到的上下文：")
    logger.info(format_docs(retrieved_docs))

    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是课程复习助手，只能依据 context 回答。context 没有的信息要直接说明没有。"),
        ("human", "context:\n{context}\n\nquestion:\n{question}"),
    ])

    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | get_chat_model()
        | StrOutputParser()
    )
    logger.info("RAG 回答 => " + rag_chain.invoke(question))


# ==============================================================================
# 【第11课】MCP：工具、资源、提示词
# ==============================================================================
async def run_mcp_review():
    """FastMCP 的本地注册与调用演示，不启动阻塞式服务。"""
    mcp = FastMCP("LangChainReviewMCP")

    @mcp.tool()
    def get_lesson_summary(lesson: str) -> str:
        """查询课程摘要，lesson 可传 09、10、11、12。"""
        data = {
            "09": "Embedding：文本向量化、相似度、向量库召回。",
            "10": "RAG：文档加载、切分、检索、生成。",
            "11": "MCP：统一暴露 tool、resource、prompt。",
            "12": "Agent：模型推理结合工具调用完成多步任务。",
        }
        return data.get(lesson, "暂无这节课的摘要。")

    @mcp.resource("review://rag-flow")
    def rag_flow() -> str:
        return "load -> split -> embed -> store -> retrieve -> generate"

    @mcp.prompt()
    def review_prompt(topic: str) -> str:
        return f"请用三句话复习 {topic}，并给一个最小可运行例子。"

    tools = await mcp.list_tools()
    logger.info("已注册 MCP 工具 => " + ", ".join(tool_def.name for tool_def in tools))

    content_blocks, structured = await mcp.call_tool("get_lesson_summary", {"lesson": "10"})
    logger.info(f"MCP call_tool 结构化结果 => {structured}")
    logger.info(f"MCP call_tool 文本结果 => {content_blocks[0].text}")
    logger.info("MCP resource/prompt 已注册：review://rag-flow / review_prompt(topic)")


def demo03_mcp():
    """【第11课】FastMCP / tool / resource / prompt / call_tool"""
    logger.info("【第11课】MCP：工具、资源、提示词")
    asyncio.run(run_mcp_review())


# ==============================================================================
# 【第12课】Agent：create_agent + 工具调用
# ==============================================================================
PRODUCT_DATABASE = {
    "无线耳机": [
        {"id": "WH-1000XM5", "name": "索尼 WH-1000XM5", "popularity": 95, "stock": 10},
        {"id": "QC45", "name": "Bose QuietComfort 45", "popularity": 88, "stock": 0},
        {"id": "AIRMAX", "name": "苹果 AirPods Max", "popularity": 92, "stock": 5},
    ],
    "游戏鼠标": [
        {"id": "GPW", "name": "罗技 G Pro 无线", "popularity": 90, "stock": 8},
        {"id": "VIPER", "name": "雷蛇 Viper V2 Pro", "popularity": 87, "stock": 12},
    ],
}


@tool
def search_products(query: str) -> str:
    """搜索产品并返回按受欢迎度排序的结果。"""
    matched_category = None
    for category in PRODUCT_DATABASE:
        if category in query or category.replace("无线", "") in query:
            matched_category = category
            break

    if not matched_category:
        return f"未找到与 {query} 匹配的产品。"

    products = sorted(
        PRODUCT_DATABASE[matched_category],
        key=lambda item: item["popularity"],
        reverse=True,
    )
    return "\n".join(
        f"{item['id']} | {item['name']} | 热度 {item['popularity']} | 库存 {item['stock']}"
        for item in products
    )


class InventoryArgs(BaseModel):
    product_id: str = Field(description="产品 ID，例如 WH-1000XM5")


@tool(args_schema=InventoryArgs)
def check_inventory(product_id: str) -> str:
    """检查指定产品 ID 的库存。"""
    for products in PRODUCT_DATABASE.values():
        for item in products:
            if item["id"] == product_id:
                return f"{item['name']} 当前库存 {item['stock']} 件。"
    return f"未找到产品 ID：{product_id}"


def print_agent_trace(messages):
    """把 Agent 的工具调用过程打印出来，便于观察 ReAct 循环。"""
    for msg in messages:
        msg_type = msg.__class__.__name__
        tool_calls = getattr(msg, "tool_calls", None)
        if msg_type == "AIMessage" and tool_calls:
            logger.info("AIMessage 工具调用：")
            for call in tool_calls:
                logger.info(f"  {call['name']}({call['args']})")
        elif msg_type == "ToolMessage":
            logger.info(f"ToolMessage 观察结果：{msg.content}")
        elif msg_type == "AIMessage" and getattr(msg, "content", None):
            logger.info(f"AIMessage 最终回答：{msg.content}")


def demo04_agent():
    """【第12课】create_agent / tools / ReAct 风格工具调用"""
    logger.info("【第12课】Agent：工具调用与执行轨迹")

    agent = create_agent(
        model=get_chat_model(),
        tools=[search_products, check_inventory],
        system_prompt=(
            "你是电商助手。需要先搜索产品，再检查最受欢迎产品的库存，"
            "最后用简洁中文给出推荐。"
        ),
    )

    result = agent.invoke({
        "messages": [
            {"role": "user", "content": "帮我找最受欢迎的无线耳机，并确认是否有库存。"}
        ]
    })
    print_agent_trace(result["messages"])


# ==============================================================================
# 【第12课扩展】A2A：多个专属 Agent / Runnable 由总协调器调度
# ==============================================================================
@tool("BookFlight", description="预订机票，参数 departure、arrival、date")
def book_flight(departure: str, arrival: str, date: str) -> str:
    """模拟携程机票 Agent 的业务能力。"""
    return f"机票已预订：{date} {departure} -> {arrival}，航班 CA1885，14:00 起飞。"


@tool("BookHotel", description="预订酒店，参数 city、near_by、check_in、check_out")
def book_hotel(city: str, near_by: str, check_in: str, check_out: str) -> str:
    """模拟美团酒店 Agent 的业务能力。"""
    return f"酒店已预订：{city}{near_by}附近，{check_in} 入住，{check_out} 离店。"


@tool("BookTaxi", description="预约打车，参数 start、end、time")
def book_taxi(start: str, end: str, time: str) -> str:
    """模拟滴滴打车 Agent 的业务能力。"""
    return f"打车已预约：{time} 从 {start} 到 {end}。"


def demo05_a2a():
    """【第12课扩展】A2A 调度：多个单一职责工具由总协调器串起来"""
    logger.info("【第12课扩展】A2A：多 Agent 协作调度")

    def coordinator(_: dict) -> str:
        flight = book_flight.func("北京", "上海", "2026-02-01")
        hotel = book_hotel.func("上海", "浦东机场", "2026-02-01", "2026-02-02")
        taxi = book_taxi.func("上海浦东机场T2", "上海浦东机场酒店", "2026-02-01 16:40")
        return "\n".join([
            "A2A 协作结果：",
            f"1. {flight}",
            f"2. {hotel}",
            f"3. {taxi}",
        ])

    a2a_chain = RunnableLambda(coordinator)
    logger.info(a2a_chain.invoke({"input": "安排北京到上海的一日行程"}))


# ==============================================================================
# 综合示例：把 RAG 检索器封装成 Agent 工具
# ==============================================================================
def demo06_rag_agent():
    """
    综合复用 09~12：
      - 第09/10课：Embedding + Retriever
      - 第08/12课：把检索器封装为工具，让 Agent 自己决定何时检索
      - 第12课：create_agent 执行多步问答
    """
    logger.info("【综合】RAG + Agent：把知识库检索封装成工具")

    retriever = build_retriever()

    @tool
    def search_course_notes(question: str) -> str:
        """检索 LangChain 后半段课程笔记，用于回答课程概念、代码含义和章节归属。"""
        docs = retriever.invoke(question)
        return format_docs(docs)

    agent = create_agent(
        model=get_chat_model(),
        tools=[search_course_notes],
        system_prompt=(
            "你是 LangChain 复习助手。遇到课程概念或内部代码含义，必须先调用工具检索课程笔记，"
            "再依据检索结果回答。"
        ),
    )

    result = agent.invoke({
        "messages": [
            {"role": "user", "content": "00000 和 A0001 是什么意思？它们属于哪类复习知识？"}
        ]
    })
    print_agent_trace(result["messages"])


# ==============================================================================
# 主程序：按课程顺序依次运行
# ==============================================================================
def main():
    demos = [
        demo01_embedding_similarity,  # 第09课
        demo02_rag,                   # 第10课
        demo03_mcp,                   # 第11课
        demo04_agent,                 # 第12课
        demo05_a2a,                   # 第12课扩展
        demo06_rag_agent,             # 综合
    ]
    for fn in demos:
        print("\n" + "=" * 70)
        try:
            fn()
        except Exception as exc:
            logger.error(f"{fn.__name__} 运行出错：{type(exc).__name__}: {exc}")
    print("\n" + "=" * 70)
    logger.success("09~12 复习示例运行完毕")


if __name__ == "__main__":
    main()
