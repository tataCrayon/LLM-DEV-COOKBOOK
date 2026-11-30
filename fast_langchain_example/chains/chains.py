import os
from dotenv import load_dotenv

# 基础对话所需
from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import SystemMessage, HumanMessage

# 提示模板
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
# 输出解析器
from langchain_core.output_parsers import StrOutputParser

# 用于传递原始输入或修改字典
from langchain_core.runnables import RunnablePassthrough

"""
【LangChain 1.0 重要变化】
旧版的 LLMChain、SequentialChain、SimpleSequentialChain、ConversationChain 等封装好的"链类"
在 1.0 中已被移除（连同整个 langchain.chains 模块）。
现在唯一推荐的链构建方式是 LCEL（LangChain Expression Language）：
    链 = 提示模板 | 模型 | 输出解析器
用 "|" 把组件像管道一样串起来，invoke / stream / batch 等接口全部通用。
下面这个例子演示了"生成标题 -> 基于标题写故事梗概"的两步串联。
"""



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
        temperature=0.7,  # 创作类任务用较高温度，答案更有想象力；要确定性输出可降到 0
        max_tokens=1024,
        timeout=None,
        max_retries=2,
        api_key=api_key
    )


def test_simple_sequential_chain():
    print("测试LCEL串联链（旧 SequentialChain 的替代写法）")
    # step 1:创建生成故事标题的链实例1
    deepseek = create_deepseek_llm()
    title_prompt = ChatPromptTemplate.from_template(
        "你是一位富有想象力的作家。为一个关于“{topic}”的短篇故事写一个引人入胜的标题。"
    )
    title_chain = title_prompt | deepseek | StrOutputParser()  # LCEL：模板 | 模型 | 解析器

    # step 2:创建基于标题写故事情节的链实例2
    synopsis_prompt = ChatPromptTemplate.from_template(
        "你是一位编剧。根据以下标题写一个简短的故事情节（大约100字）：\n标题：{story_title}"
    )
    """
    旧版用 SimpleSequentialChain 自动把第一个链的输出塞给第二个链；
    现在显式地用 RunnablePassthrough.assign() 把上游结果"添加"到输入字典里，
    再用一个 lambda 把字段映射成下一个链需要的输入变量名。
    数据怎么流动一目了然，这是 LCEL 相比旧链类最大的优点。
    """
    synopsis_chain = synopsis_prompt | deepseek | StrOutputParser()

    """
    setp 3:在链之间传递值 使用RunnablePassthrough.assign()

    """
    full_chain = RunnablePassthrough.assign(
        story_title_from_llm=title_chain
    ) | {"story_title": lambda x: x["story_title_from_llm"], } | synopsis_chain

    # step 4:运行链
    topic_input = "一个能与动物对话的女孩"
    try:
        print(f"\n为主题“{topic_input}”生成故事:")
        synopsis = full_chain.invoke({"topic": "一个能与动物对话的女孩"})
        print(f"生成的故事概要: {synopsis}")
    except Exception as e:
        import traceback
        print(f"\n生成故事失败: {e}")
        traceback.print_exc()


if __name__ == '__main__':
    test_simple_sequential_chain()
