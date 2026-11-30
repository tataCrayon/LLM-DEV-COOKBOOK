# LLM-Dev-Cookbook

![Project Banner](https://placehold.co/1200x400/000000/FFFFFF/png?text=LLM-Dev-Cookbook)

1️⃣这是一个帮助开发者快速入门**LLM应用开发**的学习笔记集合。 

2️⃣有学习路线可供参考，以及收集汇总了一些资料（持续更新）。 

3️⃣提供了可快速入门且能运行的 demo——使用Python编写的RAG、Agent与LangChain demo。


🌠🌠🌠[🛄LLM应用开发教程汇总](doc/LLM应用开发教程汇总.md)🌠🌠🌠




我的其他RAG、Agent项目，doc/ system design在入门阶段有一定参考价值。  
- 🌠[llm-for-python-developers](https://github.com/tataCrayon/llm-for-python-developers)🌠   
智能问答系统(RAG)：基于用户画像的RAG实践。使用FastAPI架构，结构清晰，在doc/system design有设计详情。

- 🌠[llm-for-java-developers](https://github.com/tataCrayon/llm-for-java-developers)🌠   
使用LangChain4j开发的Agent系统。

我的LoRA微调项目：
- 🌠[easy-tune](https://github.com/tataCrayon/easy-tune)🌠    
一个基于Qwen2.5-1.5B-Instruct模型的文风迁移微调框架，通过LoRA技术实现个性化写作风格学习。




# 😺学习路线  

LLM应用开发学习路线参考如下：

![image](doc/my_note/LLM应用开发学习路线.png)


---

# 🚀 项目特色

*   **📚 从0~1循序渐进**: 代码示例从Python基础、RAG核心组件到开发框架。

*   **🛠️ 开箱即练**: 所有example均有完善注释，边学边练。

*   **🌱 持续更新**: 目标是入门到进阶，持续更新。2026-11 起示例代码已全面升级到 **LangChain 1.x**（`create_agent` + LCEL + LangGraph），旧版 0.x 的 `AgentExecutor`/`LLMChain` 等 API 已淘汰，不再使用。



# 📂 项目结构

本项目结构如下：
```txt
├── data/ # 存放原始数据文件 (如 .pdf, .txt)
│
├── doc/ # 存放学习资料、设计文档、参考链接等 !!!CORE!!!
│
├── embedding_example/ # 示例: 直接用 transformers/faiss 做文本(多模态)嵌入与检索评估
│
├── fast_agent_example/ # 示例: 一个结构化的 Agent 小项目 (LLM+工具+回调+LLM评估)
│ ├── agent_creator.py
│ ├── callbacks/
│ ├── evaluators/
│ ├── llms/
│ ├── tools/
│ └── main.py
│
├── fast_langchain_example/ 
│ ├── chains/ # 业务逻辑链的具体实现
│ ├── core/ # 应用核心组件 (加载器、切分器、嵌入等)
│ └── prompt/ # 提示词模板管理
│
├── fast_python_example/ # 基础: LLM开发相关的Python基础知识示例
│ ├── base_python/
│ └── llm_python/
│
├── fast_rag_example/ # 示例: RAG各组件的独立、可运行示例
│ ├── example_chromadb.py
│ ├── example_embedding_zh.py
│ └── ...
│
├── prompt_library # prompt库
│
├── scripts/ # 存放独立的工具脚本 (如数据下载、预处理)
├── tests/ # 自动化测试用例
├── .env # 环境变量示例文件 (请复制为.env并填入您的密钥)
├── .gitignore # Git忽略文件配置
└── README.md
```

- fast_langchain_example  
相较官网示例，本项目example组件联系更密接，有关联承接。  
deepseek_chat.py:使用LangChain构建DeepSeek+联网搜索的Agent。  
其他：LangChain各组件example  

- fast_python_example  
LLM开发相关的Python基础知识示例  

- fast_rag_example  
RAG各组件的独立、可运行示例  

- prompt_library  
prompt库

---

# ⚙️ 如何开始

请遵循以下步骤来配置和运行本项目。

## 1. 克隆仓库

```bash
git clone https://github.com/tataCrayon/LLM-DEV-COOKBOOK.git
```
## 2. 创建并激活虚拟环境（可选，想快速过一遍则跳过）
建议使用虚拟环境来隔离项目依赖。注意：LangChain 1.x 要求 **Python ≥ 3.10**。
```
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

## 3. 安装依赖
项目所需的所有库都记录在 requirements.txt 文件中。
```bash
pip install -r requirements.txt
```
> 说明：requirements.txt 只列核心 LLM 依赖（可直接 `pip install`）。
> 嵌入相关的示例（`fast_rag_example/example_embedding_zh.py`、`embedding_example/`、`fast_langchain_example/simple_rag.py`）
> 还需要 PyTorch 与 sentence-transformers，见 requirements.txt 底部的"嵌入/深度学习可选依赖"说明。

## 4. 配置环境变量

您需要一个地方存放API密钥等敏感信息，即创建一个`.env`文件。

```bash
# .env示例文件
DEEPSEEK_API_KEY="sk-xxx"
```

> 教程中的联网搜索 Agent 使用 DuckDuckGo（免费、无需密钥）。
> `SERPAPI_API_KEY` 仅 `tests/serp_test.py` 的对比测试需要，可选。

# 📖 如何使用

建议您按照以下顺序来探索这个项目：

Python基础 (fast_python_example): 学习LLM应用开发必须了解的Python知识。

RAG组件 (fast_rag_example):您可以逐个运行此目录下的example_*.py文件，以理解RAG（检索增强生成）的每个关键部分是如何工作的。

完整应用 (fast_langchain_example): 当您理解了各个组件后，可以研究这个目录。它向您展示了如何将所有独立的组件有机地组织起来，构建成一个完整的、可维护的聊天机器人或RAG应用。

文档 (doc): 此目录存放了为您整理的LLM相关的学习资料，可以作为您深入学习的参考。

# ✨学习方法总结

- **公开学习，输出倒逼输入。**
- **借鉴别人的学习路线与笔记，结合书籍，多看优秀的Github项目。**
- **将自己学习、整理的思路形成Prompt，以让大模型辅助回答整理格式。**
- **和代码片段库一样，要有自己的Prompt库。**
- **问题主导。学完后找一些常见QA回答，学的时候也带着问题去学。**
- **知识面有广度后，阅读源码，尝试手搓代码。**
- **简化主干，尝试一句话总结复杂描述。**
- **定期计划梳理，多个事项长期并行有点累人，可以做专项突破。**
- **学习完一阶段的知识后，可以去看一下面试题做补充。**