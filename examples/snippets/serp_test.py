
# 直接使用serp-api（可选：SerpAPI 是付费服务，需要 SERPAPI_API_KEY）
# 注意：旧导入路径 langchain.utilities 已移除，SerpAPIWrapper 现在在 langchain_community.utilities

from langchain_community.utilities import SerpAPIWrapper
# Initialize the SerpAPI wrapper
search = SerpAPIWrapper()
# Perform the search
results = search.run("What is LangChain?")
print(results)

# 教程主线的联网搜索 Agent 使用免费的 DuckDuckGo（无需密钥），
# 见 examples/fast_langchain_example/deepseek_chat.py 与 examples/fast_agent_example/tools/web_tools.py。
