import os
from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek

# 提示模板
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser

# 1. 加载环境变量
# 这会从 .env 文件中加载 DEEPSEEK_API_KEY
load_dotenv()

def get_deepseek_key():
    key = os.getenv('DEEPSEEK_API_KEY')
    if key is None:
        raise ValueError(
            "DEEPSEEK_API_KEY 未在环境变量中找到。")
    return key

# --- LLM 初始化 ---


def create_deepseek_llm():
    api_key = get_deepseek_key()
    # get_deepseek_key 已经检查了 key 是否存在，这里无需重复检查
    return ChatDeepSeek(
        model="deepseek-chat",
        temperature=0.1,  # 低温度，更具确定性
        max_tokens=1024,
        timeout=None,
        max_retries=2,
        api_key=api_key
    )

# --- 创建带上下文的模板 ---
def create_langchain_teacher_template():
    return ChatPromptTemplate.from_messages([
        ("system", "你是一个乐于助人的LangChain专家，基于对话历史提供准确、简洁的回答。"),
        # MessagesPlaceholder 是一个"消息占位符"：运行时会把一组历史消息整体插入这里
        MessagesPlaceholder(variable_name="history"),
        ("human", "{actual_user_input}")
    ])

# --- 测试带上下文的对话 ---
def test_context_aware_template_call():
    llm = create_deepseek_llm()
    prompt_template = create_langchain_teacher_template()

    """
    【LangChain 1.0 重要变化】
    旧版教程在这里会用 ConversationChain + ConversationBufferMemory 自动维护历史。
    1.0 中这两者都已被移除，官方推荐的轻量做法是：
    自己用一个列表保存消息，每轮把 HumanMessage / AIMessage 追加进去，
    经由 MessagesPlaceholder 注入提示。数据流向完全透明。
    如果需要跨请求持久化记忆（重启不丢、多会话隔离），用 LangGraph 的 checkpointer，
    见 prompt/memory.py 的示例。
    """
    history = []  # 手动维护的对话历史
    chain = prompt_template | llm | StrOutputParser()

    # 第一次提问
    user_question_1 = "你好，请问LangChain组件Prompt Templates可以做什么？"
    print(f"\n用户提问: {user_question_1}")
    answer_1 = chain.invoke({"history": history, "actual_user_input": user_question_1})
    print("AI回答:", answer_1)
    # 把本轮问答追加进历史，下一轮就会出现在 MessagesPlaceholder 里
    history.append(HumanMessage(content=user_question_1))
    history.append(AIMessage(content=answer_1))

    # 第二次提问，依赖上下文
    user_question_2 = "那它支持多轮对话吗？"
    print(f"\n用户提问: {user_question_2}")
    answer_2 = chain.invoke({"history": history, "actual_user_input": user_question_2})
    print("AI回答:", answer_2)

    # 查看当前历史内容
    print("\n--- 当前对话历史 ---")
    for msg in history:
        print(f"- {msg.type}: {msg.content[:60]}...")


if __name__ == '__main__':
    test_context_aware_template_call()
