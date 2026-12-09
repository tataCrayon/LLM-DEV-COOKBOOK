"""
LangChain 1.x 中的回调示例。

【与旧版对比】
旧版 AgentExecutor 时代常用 on_agent_action(AgentAction) 统计轮次，
但 AgentAction 是旧 Agent 的专属事件，1.x 的 create_agent（LangGraph 内核）不再触发它。
回调体系本身没有变，监听"模型层"事件即可：
  - on_chat_model_start: Agent 每思考一轮都会调用一次模型，从这里计数
  - on_llm_end:          拿到模型返回，记录交互轨迹
    （注意：1.x 里结束事件走 on_llm_end，on_chat_model_end 并不保证触发，
     所以这里用 on_chat_model_start + on_llm_end 的组合，实测最稳。）
"""
from typing import Any, Dict, List

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult


class ModelCallCounterCallback(BaseCallbackHandler):
    """在模型每次被调用前打印思考轮次"""
    def __init__(self):
        self.call_count = 0

    def on_chat_model_start(self, serialized: Dict[str, Any],
                            messages: List[List[BaseMessage]], **kwargs: Any) -> Any:
        self.call_count += 1
        print(f"\n--- 🤔 思考轮次: {self.call_count} ---")


class AgentTraceCallback(BaseCallbackHandler):
    """捕获并存储 Agent 与 LLM 之间完整交互记录的回调处理器"""
    def __init__(self):
        self.trace = ""

    def on_chat_model_start(self, serialized: Dict[str, Any],
                            messages: List[List[BaseMessage]], **kwargs: Any) -> Any:
        # messages 是"每个模型一组消息列表"，单模型场景下只有一组
        self.trace += "\n--- PROMPT TO LLM ---\n"
        for msg_group in messages:
            for m in msg_group:
                content = m.content if isinstance(m.content, str) else str(m.content)
                self.trace += f"[{m.type}] {content}\n"

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> Any:
        # LLMResult.generations 是二维列表：[每条输入][每个候选]
        generation = response.generations[0][0]
        # ChatGeneration.text 是消息内容的字符串形式
        self.trace += f"--- RESPONSE FROM LLM ---\n{generation.text}\n"
