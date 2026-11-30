import os
from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek

# LangChain 1.x 构建 Agent 的唯一官方入口（LangGraph 内核）
from langchain.agents import create_agent
# @tool 装饰器：把普通函数声明为 Agent 可调用的工具
from langchain_core.tools import tool
# 社区维护的 DuckDuckGo 免费搜索工具（依赖 ddgs 包，无需 API 密钥）
from langchain_community.tools import DuckDuckGoSearchRun


# 1. 加载环境变量
# 这会从 .env 文件中加载 DEEPSEEK_API_KEY
load_dotenv()

# 检查API密钥是否已设置
def get_deepseek_key():
    key = os.getenv('DEEPSEEK_API_KEY')
    if key is None:
        raise ValueError("DEEPSEEK_API_KEY not found in environment variables.")
    return key

# --- LLM 初始化 ---
def create_deepseek_llm():
    api_key = get_deepseek_key()
    if not api_key:
        raise ValueError("没有ds key")
    return ChatDeepSeek(
        model="deepseek-chat",
        temperature=0,
        max_tokens=None,
        timeout=None,
        max_retries=2,
        api_key=api_key
    )

# --- 定义联网搜索工具 ---
@tool
def web_search(query: str) -> str:
    """当需要联网搜索最新信息、时事新闻或不确定的事实时，使用此工具。输入应是一个精确的搜索关键词。"""
    print(f"\n>> 调用联网搜索工具，查询：'{query}'")
    search = DuckDuckGoSearchRun()
    return search.run(query)

"""
【LangChain 1.0 重要变化】
旧版教程在这里用 initialize_agent(tools, llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION)
配合 load_tools(["serpapi"]) 做联网搜索。1.0 中 initialize_agent / AgentExecutor / AgentType
已全部移除，统一改用 create_agent；serpapi 需要付费密钥，这里换成免费的 DuckDuckGo。

create_agent 内部就是一个 ReAct 循环：
  模型思考 -> 决定调用哪个工具 -> 拿到工具结果 -> 继续思考 -> ... -> 给出最终答案
你不再需要手写 ReAct 提示词模板，框架自动完成。
"""

def create_search_agent():
    deepseek = create_deepseek_llm()
    agent = create_agent(
        model=deepseek,
        tools=[web_search],
        # system_prompt 相当于旧版提示词里的"人设与规则"部分，工具循环的格式约束由框架处理
        system_prompt=(
            "你是一个接入互联网搜索的研究助手。"
            "遇到时效性问题（新闻、行情、最新版本等）必须先调用 web_search 获取信息，"
            "再基于搜索结果用中文回答。"
        ),
    )
    return agent

def test_simple_llm_call():
    llm = create_deepseek_llm()
    # 封装消息
    # LangChain 支持的消息类型如下：
    # - 'human': 人类消息
    # - 'user': 用户消息
    # - 'ai': AI 消息
    # - 'assistant': 助手消息
    # - 'function': 函数消息
    # - 'tool': 工具消息
    # - 'system': 系统消息
    # - 'developer': 开发者消息
    messages = [
        ("system","您是一个LangChain入门大师，代码助手"),
        ("human","你好，langchain集成deepseek。请问怎么联网搜索？")
    ]

    for chunk in llm.stream(messages):
        print(chunk.text, end="")  # 注意：1.x 中 text 是属性而非方法

def test_agent_with_internet_search():
    """
    测试llm联网搜索
    """
    print("测试 Agent 进行网络搜索 (LangChain 1.x create_agent)")
    agent = create_search_agent()

    result = agent.invoke(
        {"messages": [{"role": "user",
                       "content": "介绍一下长沙大模型岗位要求、技术栈"}]}
    )

    # 返回的是完整消息列表：HumanMessage -> AIMessage(工具调用) -> ToolMessage(搜索结果) -> ... -> AIMessage(最终答案)
    print("\n--- 本轮消息轨迹 ---")
    for msg in result["messages"]:
        preview = str(msg.content)[:80].replace("\n", " ")
        print(f"- [{msg.type}] {preview}...")

    print("\n--- Agent 最终回答 ---")
    print(result["messages"][-1].content)


if __name__ == '__main__':
    test_agent_with_internet_search()
