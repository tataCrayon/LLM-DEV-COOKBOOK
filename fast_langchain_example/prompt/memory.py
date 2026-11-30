import os
from dotenv import load_dotenv
# 基础对话所需
from langchain_deepseek import ChatDeepSeek

# LangChain 1.x 的 Agent 构建入口（内部由 LangGraph 驱动）
from langchain.agents import create_agent
# LangGraph 的记忆组件：checkpointer 负责"把每轮对话存档"
from langgraph.checkpoint.memory import InMemorySaver


# 1. 加载环境变量
# 这会从 .env 文件中加载 DEEPSEEK_API_KEY
load_dotenv()


def get_deepseek_key():
    key = os.getenv('DEEPSEEK_API_KEY')
    if key is None:
        raise ValueError(
            "DEEPSEEK_API_KEY not found in environment variables.")
    return key

# --- LLM 初始化 ---


def create_deepseek_llm():
    api_key = get_deepseek_key()
    if not api_key:
        raise ValueError("没有ds key")
    return ChatDeepSeek(
        model="deepseek-chat",
        temperature=0.1,  # 低温度，更具确定性
        max_tokens=1024,
        timeout=None,
        max_retries=2,
        api_key=api_key
    )

# --- 创建带记忆的对话 Agent ---


def create_memory_agent():
    llm = create_deepseek_llm()

    """
    【LangChain 1.0 重要变化】
    旧版的 ConversationChain + ConversationBufferMemory / ConversationBufferWindowMemory
    在 1.0 中已被整体移除（langchain.memory 模块不复存在）。
    新的"记忆"方案由 LangGraph 的 checkpointer 承担：
      - InMemorySaver: 记忆保存在进程内存里（本例）。重启程序即丢失。
      - 生产环境可换成 SqliteSaver / PostgresSaver 等，接口完全一致。
    记忆按 thread_id 隔离：同一个 thread_id 的多轮对话会被自动拼接，
    不同 thread_id 之间互不干扰——这就是"多会话"的实现方式。
    """
    checkpointer = InMemorySaver()

    agent = create_agent(
        model=llm,
        tools=[],  # 纯聊天不需要工具
        system_prompt="你是一个乐于助人的LangChain专家，擅长简洁明了地解释概念。",
        checkpointer=checkpointer,  # 挂上记忆组件
    )
    return agent


# --- 带记忆的多轮对话测试 ---
def test_conversation_with_checkpointer_memory():
    agent = create_memory_agent()

    # thread_id 相当于"会话ID"，同一线程的历史会被自动带入每一轮
    config = {"configurable": {"thread_id": "demo-chat-1"}}

    print("\n第一轮对话")
    result = agent.invoke(
        {"messages": [{"role": "user",
                       "content": "你好，我是啾啾。请问Agent的记忆（Memory）组件是做什么用的？"}]},
        config=config,
    )
    print("AI 回答:", result["messages"][-1].content)

    print("\n--- 查看当前记忆内容 ---")
    # checkpointer 中该线程累积的全部消息（含本轮），每轮自动追加
    print(f"当前线程共有 {len(result['messages'])} 条消息")

    print("\n第二轮对话 (测试 AI 是否还记得我叫啾啾):")
    result = agent.invoke(
        {"messages": [{"role": "user",
                       "content": "很好，那我刚才告诉你我的名字了吗？如果说了，是什么？"}]},
        config=config,
    )
    print("AI 回答:", result["messages"][-1].content)

    """
    【窗口记忆怎么办？】
    旧版 ConversationBufferWindowMemory(k=2) 用来防止历史无限增长。
    1.x 中等效做法是在每轮调用模型前裁剪消息，常用两种：
      1. langchain_core.messages.trim_messages(max_tokens=..., ...) 裁剪到指定 token 预算；
      2. create_agent(..., pre_model_hook=...) 在每次调用模型前对 state["messages"] 做裁剪/摘要。
    属于进阶用法，入门阶段用 InMemorySaver 即可，历史过长时再引入。
    """
    print("\n--- 测试结束 InMemorySaver ---")


if __name__ == '__main__':
    test_conversation_with_checkpointer_memory()
