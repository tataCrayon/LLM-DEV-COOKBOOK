from .agent_creator import create_research_agent
from .callbacks.agent_callbacks import ModelCallCounterCallback, AgentTraceCallback
from .evaluators.agent_evaluator import evaluate_agent_trace

def run_research_agent(question: str):
    """
    针对一个研究问题，初始化并运行研究员Agent。
    """
    print(f"--- 收到研究任务 ---")
    print(f"问题: {question}")

    agent = create_research_agent()

    # 创建回调处理器
    call_counter = ModelCallCounterCallback()
    trace_collector = AgentTraceCallback()

    # recursion_limit 是 LangGraph 图的最大执行步数，
    # Agent 每思考一轮约消耗 2 步（模型步 + 工具步），相当于旧版 max_iterations 的保险丝
    config = {
        "callbacks": [call_counter, trace_collector],
        "recursion_limit": 50,
    }

    try:
        # 运行Agent（LangChain 1.x：返回值是完整的状态字典，消息轨迹在 "messages" 里）
        result = agent.invoke(
            {"messages": [{"role": "user", "content": question}]},
            config=config,
        )

        messages = result["messages"]
        final_answer = messages[-1].content

        # 消息轨迹一览：Human -> AI(发起工具调用) -> Tool(工具结果) -> ... -> AI(最终答案)
        print("\n--- 消息轨迹一览 ---")
        for msg in messages:
            preview = str(msg.content)[:80].replace("\n", " ")
            print(f"- [{msg.type}] {preview}...")

        agent_trace = trace_collector.trace

        print("\n--- Agent执行完毕 ---")
        print("最终答案:")
        print(final_answer)
        print(f"\n模型共被调用 {call_counter.call_count} 次")
        print("\n==================================================")

        # 我们可以打印或返回轨迹用于后续评估
        print("--- Agent完整思考轨迹 (已被回调捕获) ---")
        print(agent_trace)
        print("\n==================================================")

        # 调用LLM评委进行评估
        evaluate_agent_trace(
            question=question,
            agent_trace=agent_trace,
            final_answer=final_answer
        )

    except Exception as e:
        print(f"\n--- Agent执行过程中发生错误 ---")
        print(e)

# 这段代码使得我们可以直接运行这个文件来进行测试
if __name__ == '__main__':
    # 加载环境变量
    from dotenv import load_dotenv
    import os

    # 我们需要向上两级找到.env文件
    dotenv_path = os.path.join(os.path.dirname(__file__), '..', '.env')
    load_dotenv(dotenv_path=dotenv_path)

    research_question = "对比Java和Python在构建LLM应用中的优劣势，并列出各自的主流框架。"
    run_research_agent(research_question)
