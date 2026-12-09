# LangChain 1.x 的 Agent 构建入口（LangGraph 内核）
from langchain.agents import create_agent

# 从我们自己的模块中导入工具列表
from .tools.web_tools import web_tools_list
# 从llms获取llm
from .llms.llm_clients import deepseek_llm
# 从配置导入系统提示词
from .configs.prompt_config import AGENT_SYSTEM_PROMPT


def create_research_agent():
    """创建并返回一个配置好的研究 Agent

    【与旧版对比】
    旧版: create_react_agent(llm, tools, prompt) + AgentExecutor(agent=..., tools=..., max_iterations=10)
    1.x : create_agent(model=..., tools=..., system_prompt=...) 一行搞定，
          返回的就是一个可 invoke / stream 的 LangGraph 图，无需单独的 Executor。
    循环步数上限通过调用时的 config={"recursion_limit": N} 控制（见 main.py）。
    """
    llm = deepseek_llm()

    agent = create_agent(
        model=llm,
        tools=web_tools_list,
        system_prompt=AGENT_SYSTEM_PROMPT,
    )
    return agent
