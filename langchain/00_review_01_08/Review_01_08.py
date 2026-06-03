# -*- coding: utf-8 -*-
"""
================================================================================
 LangChain 01~08 综合复习示例（使用 DeepSeek）
================================================================================
本文件把第 01 课到第 08 课学过的核心知识点串成一个完整、可运行的程序，
方便你对照复习。每一段（demoXX）对应一节课，函数开头都标注了【第X课】。
没有引入 08 课之后的新知识（不涉及 Agent / RAG / 向量库 / MCP）。

运行前：在项目根目录的 .env 中配置  DEEPSEEK_API_KEY=sk-xxxx
运行：   .venv/bin/python langchain/00_review_01_08/Review_01_08.py

涉及到的知识点速览：
  第01/02课  环境与模型      init_chat_model / ChatDeepSeek / 模型参数(temperature)
  第04课     提示词          ChatPromptTemplate / PromptTemplate / partial / 占位符 / 外部加载
  第05课     输出解析器      StrOutputParser / JsonOutputParser / PydanticOutputParser / with_structured_output
  第06课     LCEL 链         顺序链(|) / 并行链 / 函数链 / 分支链 / print_ascii
  第07课     记忆            InMemoryChatMessageHistory / RunnableWithMessageHistory
  第08课     工具            @tool / args_schema / bind_tools / JsonOutputKeyToolsParser
  综合       智能助手        把上面这些拼到一起（记忆 + 工具 + 自然语言输出）
================================================================================
"""

import os
from datetime import datetime
from typing import TypedDict, Annotated

from dotenv import load_dotenv
from loguru import logger

# —— 提示词相关（第04课）——
from langchain_core.prompts import (
    ChatPromptTemplate,
    PromptTemplate,
    MessagesPlaceholder,
    load_prompt,
)
from langchain_core.messages import HumanMessage, AIMessage

# —— 输出解析器（第05课）——
from langchain_core.output_parsers import (
    StrOutputParser,
    JsonOutputParser,
    PydanticOutputParser,
    JsonOutputKeyToolsParser,  # 第08课工具调用结果解析
)

# —— LCEL 可运行对象（第06课）——
from langchain_core.runnables import (
    RunnableParallel,
    RunnableLambda,
    RunnableBranch,
    RunnableConfig,
)

# —— 记忆（第07课）——
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# —— 工具（第08课）——
from langchain_core.tools import tool

# —— 模型（第01/02课）——
from langchain.chat_models import init_chat_model

# —— Pydantic（第05/08课用到的数据模型与校验）——
from pydantic import BaseModel, Field, field_validator

# 读取 .env，把 DEEPSEEK_API_KEY 加载进环境变量
load_dotenv(encoding="utf-8")

# 当前文件所在目录（用于稳定地加载同目录下的 prompt.json）
HERE = os.path.dirname(os.path.abspath(__file__))


# ==============================================================================
# 【第01/02课】模型：统一的“拿模型”入口
# ==============================================================================
def get_model(temperature: float = 0.0):
    """
    返回一个 DeepSeek 聊天模型。

    用 init_chat_model 创建（第01/02课）：
      - model_provider="deepseek" 后，ChatDeepSeek 会自动用官方地址，无需写 base_url
      - 等价写法（第02课）：
            from langchain_deepseek import ChatDeepSeek
            ChatDeepSeek(model="deepseek-v4-flash", api_key=os.getenv("DEEPSEEK_API_KEY"))
    """
    return init_chat_model(
        model="deepseek-v4-flash",
        model_provider="deepseek",
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        temperature=temperature,
    )


def demo01_model_and_params():
    """【第01/02课】最基础的调用 + 模型参数(temperature)"""
    logger.info("【第01/02课】模型基础调用与参数")

    # 1) 最基础：invoke 返回一个 AIMessage，.content 才是文本
    model = get_model(temperature=0.0)
    resp = model.invoke("用一句话介绍 LangChain。")
    logger.info(f"基础调用 .content => {resp.content}")

    # 2) 模型参数：temperature 越大输出越发散。这里调高后连问两次，对比差异
    creative = get_model(temperature=1.3)
    for i in range(2):
        line = creative.invoke("写一句关于春天的诗，14字以内。").content
        logger.info(f"高 temperature 第 {i + 1} 次 => {line}")


# ==============================================================================
# 【第04课】提示词模板
# ==============================================================================
def demo02_prompt():
    """【第04课】ChatPromptTemplate / 占位符 / PromptTemplate+partial / 外部加载"""
    logger.info("【第04课】提示词模板")

    # 1) ChatPromptTemplate：多角色 + 历史占位符
    #    ("placeholder", "{history}") 是 MessagesPlaceholder("history") 的简写
    chat_prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个{role}，请简短回答。"),
        ("placeholder", "{history}"),          # 这里会插入历史消息
        ("human", "{question}"),
    ])
    prompt_value = chat_prompt.invoke({
        "role": "AI助手",
        "history": [HumanMessage("我叫亮仔"), AIMessage("你好，亮仔")],
        "question": "我叫什么名字？",
    })
    logger.info("ChatPromptTemplate 渲染结果：\n" + prompt_value.to_string())

    # 2) PromptTemplate + partial_variables：把“当前时间”预先填好，调用时只传 question
    pt = PromptTemplate.from_template(
        "现在时间是：{time}，请回答我的问题：{question}",
        partial_variables={"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
    )
    logger.info("PromptTemplate(partial) => " + pt.format(question="今天几号？"))

    # 3) 外部加载：从同目录 prompt.json 读取模板（第04课 load_external）
    external = load_prompt(os.path.join(HERE, "prompt.json"), encoding="utf-8")
    logger.info("外部 prompt.json => " + external.format(name="张三", what="搞笑"))


# ==============================================================================
# 【第05课】输出解析器
# ==============================================================================
# PydanticOutputParser 要用到的数据模型（带字段校验）
class Product(BaseModel):
    """产品信息结构"""
    name: str = Field(description="产品名称")
    category: str = Field(description="产品类别")
    description: str = Field(description="产品简介")

    @field_validator("description")
    def validate_description(cls, value):
        # 字段校验：简介太短就报错（第05课要点）
        if len(value) < 10:
            raise ValueError("产品简介长度必须大于等于10")
        return value


# with_structured_output 用到的 TypedDict（第05课）
class Animal(TypedDict):
    animal: Annotated[str, "动物名称"]
    emoji: Annotated[str, "对应的 emoji 表情"]


def demo03_parsers():
    """【第05课】StrOutputParser / JsonOutputParser / PydanticOutputParser / 结构化输出"""
    logger.info("【第05课】输出解析器")
    model = get_model()

    # 1) StrOutputParser：从 AIMessage 里抽出纯字符串
    str_parser = StrOutputParser()
    raw = model.invoke("什么是 LangChain？100字以内。")
    logger.info(f"StrOutputParser => {str_parser.invoke(raw)}")

    # 2) JsonOutputParser：靠提示词要求模型输出 JSON，再解析成 dict
    json_prompt = ChatPromptTemplate.from_messages([
        ("system", "请用 JSON 回答，q 字段表示问题，a 字段表示答案。"),
        ("human", "{question}"),
    ])
    json_chain = json_prompt | model | JsonOutputParser()
    logger.info(f"JsonOutputParser => {json_chain.invoke({'question': '什么是 Python？一句话。'})}")

    # 3) PydanticOutputParser：用 get_format_instructions() 把“输出格式”塞进提示词
    p_parser = PydanticOutputParser(pydantic_object=Product)
    p_prompt = ChatPromptTemplate.from_messages([
        ("system", "你只能输出结构化 JSON：\n{format_instructions}"),
        ("human", "请生成标题为「{topic}」的产品信息"),
    ])
    # 把格式说明作为 partial 预填，链里只需传 topic
    p_chain = p_prompt.partial(format_instructions=p_parser.get_format_instructions()) | model | p_parser
    product = p_chain.invoke({"topic": "华为 Mate X7"})
    logger.info(f"PydanticOutputParser => {product}（类型：{type(product).__name__}）")

    # 4) with_structured_output：让模型直接吐出符合 TypedDict 的结构
    structured = model.with_structured_output(Animal)
    logger.info(f"with_structured_output => {structured.invoke('随便生成一种动物和它的 emoji')}")


# ==============================================================================
# 【第06课】LCEL：用 | 把组件串起来
# ==============================================================================
def demo04_lcel():
    """【第06课】顺序链 / 并行链 / 函数链 / 分支链"""
    logger.info("【第06课】LCEL 链")
    model = get_model()
    parser = StrOutputParser()

    # 1) 顺序链：prompt | model | parser（最常用的形态）
    seq_prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个{role}，请简短回答。"),
        ("human", "{question}"),
    ])
    seq_chain = seq_prompt | model | parser
    logger.info("顺序链 => " + seq_chain.invoke({"role": "AI助手", "question": "什么是大模型？一句话。"}))

    # 2) 并行链：同一个输入，同时跑多个子链并合并结果
    zh = ChatPromptTemplate.from_messages([("human", "用中文一句话介绍{topic}")]) | model | parser
    en = ChatPromptTemplate.from_messages([("human", "用英文一句话介绍{topic}")]) | model | parser
    parallel = RunnableParallel({"chinese": zh, "english": en})
    logger.info(f"并行链 => {parallel.invoke({'topic': 'LangChain'})}")
    # 把链的结构画成 ASCII 图（需要 grandalf：pip install grandalf）。
    # 没装也不影响后面的演示，所以用 try 包一下。
    logger.info("并行链结构图（print_ascii）：")
    try:
        parallel.get_graph().print_ascii()
    except ImportError:
        logger.warning("未安装 grandalf，跳过结构图。安装：pip install grandalf")

    # 3) 函数链：用 RunnableLambda 把普通 Python 函数塞进链里
    #    这里把上一步的中文结果，包装成 {"len": 长度, "text": 文本}
    to_len = RunnableLambda(lambda s: {"字数": len(s), "内容": s})
    len_chain = zh | to_len
    logger.info(f"函数链 => {len_chain.invoke({'topic': 'Python'})}")

    # 4) 分支链：根据输入里的关键词，选不同的提示词
    def is_lang(query, kw):
        return kw in query["query"]

    en_p = ChatPromptTemplate.from_messages([("system", "你是英语翻译专家"), ("human", "{query}")]) | model | parser
    jp_p = ChatPromptTemplate.from_messages([("system", "你是日语翻译专家"), ("human", "{query}")]) | model | parser
    branch = RunnableBranch(
        (lambda x: is_lang(x, "日语"), jp_p),
        en_p,  # 默认分支
    )
    logger.info("分支链(含日语) => " + branch.invoke({"query": '用日语翻译："见到你很高兴"'}))
    logger.info("分支链(默认)   => " + branch.invoke({"query": '用英语翻译："见到你很高兴"'}))


# ==============================================================================
# 【第07课】记忆：让多轮对话记住上下文
# ==============================================================================
# 全局会话仓库：按 session_id 区分不同用户的历史
_store: dict[str, InMemoryChatMessageHistory] = {}


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    """没有就新建一个内存历史对象（第07课标准写法）"""
    if session_id not in _store:
        _store[session_id] = InMemoryChatMessageHistory()
    return _store[session_id]


def build_memory_chain():
    """构建一个“带记忆”的对话链，供第07课与综合示例复用"""
    model = get_model()
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个友好的中文助理，会结合上下文回答。"),
        MessagesPlaceholder("history"),   # 历史消息注入点
        ("human", "{question}"),
    ])
    chain = prompt | model | StrOutputParser()
    # 用 RunnableWithMessageHistory 给链“包”上记忆能力
    return RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="question",   # 对应 prompt 里的 {question}
        history_messages_key="history",  # 对应 MessagesPlaceholder("history")
    )


def demo05_memory():
    """【第07课】RunnableWithMessageHistory + InMemoryChatMessageHistory"""
    logger.info("【第07课】对话记忆")
    with_history = build_memory_chain()
    # 用 session_id 区分会话；同一个 id 才能记住前面说过的话
    cfg = RunnableConfig(configurable={"session_id": "review-user-001"})

    logger.info("用户：我叫张三，爱好是学习。")
    logger.info("助手：" + with_history.invoke({"question": "我叫张三，爱好是学习。"}, cfg))
    logger.info("用户：我叫什么？我的爱好是什么？")
    logger.info("助手：" + with_history.invoke({"question": "我叫什么？我的爱好是什么？"}, cfg))


# ==============================================================================
# 【第08课】工具：让模型“调用函数”
# ==============================================================================
class AddArgs(BaseModel):
    """add_number 的参数模型（args_schema 用）"""
    a: int = Field(description="第1个加数")
    b: int = Field(description="第2个加数")


@tool(args_schema=AddArgs)
def add_number(a: int, b: int) -> int:
    """两个整数相加，返回它们的和。"""
    return a + b


@tool
def get_city_info(city: str) -> str:
    """根据城市名查询简单信息（本地模拟数据，不联网）。"""
    data = {
        "北京": "北京：中国首都，人口约 2154 万，今天多云 18℃。",
        "上海": "上海：经济中心，人口约 2487 万，今天小雨 20℃。",
        "广州": "广州：华南门户，人口约 1881 万，今天晴 26℃。",
    }
    return data.get(city, f"暂无「{city}」的数据。")


def demo06_tools():
    """【第08课】@tool / args_schema / bind_tools / JsonOutputKeyToolsParser"""
    logger.info("【第08课】工具调用")

    # 1) 工具的元信息（@tool 装饰器自动从函数名+docstring+类型注解生成）
    logger.info(f"工具名      name        = {add_number.name}")
    logger.info(f"工具说明    description = {add_number.description}")
    logger.info(f"参数 schema args        = {add_number.args}")
    logger.info(f"是否直接返回 return_direct = {add_number.return_direct}")
    # 直接调用工具（不经过模型）
    logger.info(f"直接调用 add_number(2,3) => {add_number.invoke({'a': 2, 'b': 3})}")

    # 2) bind_tools：把工具“绑定”给模型，模型自己决定要不要调用、传什么参数
    model = get_model()
    llm_with_tools = model.bind_tools([add_number])

    # JsonOutputKeyToolsParser：从模型的工具调用里取出参数 dict
    parser = JsonOutputKeyToolsParser(key_name=add_number.name, first_tool_only=True)

    # 工具链：模型挑工具+给参数 -> 解析出参数 -> 真正执行 add_number
    tool_chain = llm_with_tools | parser | add_number
    logger.info(f"工具链：'帮我算 23 加 19' => {tool_chain.invoke('帮我算一下 23 加 19 等于几')}")


# ==============================================================================
# 综合示例：把记忆 + 工具 + 自然语言输出拼起来的“智能助手”
# ==============================================================================
def demo07_assistant():
    """
    综合复用前面所有知识，做一个迷你智能助手：
      - 数学问题  -> 走【工具链】(第08课)，再用模型把结果转成自然语言(第05/06课)
      - 其它问题  -> 走【记忆对话链】(第07课)，能记住上下文
    路由用普通 Python 判断（和第06课分支链里 determine_xxx 的思路一致）。
    """
    logger.info("【综合】迷你智能助手（记忆 + 工具）")
    model = get_model()

    # —— 工具链：算出数字结果 ——
    add_parser = JsonOutputKeyToolsParser(key_name=add_number.name, first_tool_only=True)
    calc_chain = model.bind_tools([add_number]) | add_parser | add_number

    # —— 把数字结果转成一句自然语言（顺序链 + 函数链）——
    say_prompt = ChatPromptTemplate.from_messages([
        ("system", "把计算结果用一句自然中文告诉用户。"),
        ("human", "用户的问题是：{q}，计算结果是：{r}"),
    ])
    say_chain = say_prompt | model | StrOutputParser()

    # —— 记忆对话链（第07课，复用上面构建好的）——
    chat_chain = build_memory_chain()
    cfg = RunnableConfig(configurable={"session_id": "assistant-session"})

    def looks_like_math(text: str) -> bool:
        # 简单判断：包含“加”/“+”就当成数学题
        return ("加" in text) or ("+" in text)

    def ask(question: str):
        logger.info(f"用户 => {question}")
        if looks_like_math(question):
            result = calc_chain.invoke(question)                   # 工具算出数字
            answer = say_chain.invoke({"q": question, "r": result})  # 再润色成自然语言
        else:
            answer = chat_chain.invoke({"question": question}, cfg)  # 走记忆对话
        logger.info(f"助手 => {answer}")

    # 三轮对话：先自我介绍（进记忆）-> 算数学题（走工具）-> 回忆名字（验证记忆还在）
    ask("你好，我叫李四。")
    ask("帮我算一下 100 加 250 等于多少？")
    ask("还记得我叫什么吗？")


# ==============================================================================
# 主程序：按课程顺序依次运行
# ==============================================================================
def main():
    demos = [
        demo01_model_and_params,  # 第01/02课
        demo02_prompt,            # 第04课
        demo03_parsers,           # 第05课
        demo04_lcel,              # 第06课
        demo05_memory,            # 第07课
        demo06_tools,             # 第08课
        demo07_assistant,         # 综合
    ]
    for fn in demos:
        print("\n" + "=" * 70)
        try:
            fn()
        except Exception as e:
            # 某一段出错（比如网络波动）不影响后面继续复习
            logger.error(f"{fn.__name__} 运行出错：{type(e).__name__}: {e}")
    print("\n" + "=" * 70)
    logger.success("全部复习示例运行完毕 ✅")


if __name__ == "__main__":
    main()
