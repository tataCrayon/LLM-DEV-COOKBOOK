# examples —— 可运行案例归档

> **先说清楚：这里是快速入门 demo——先跑起来看效果，别先读。**
> 30 分钟能跑完最关键的那个（`fast_agent_example/`）。跑通之后你才知道每个零件在干什么，那时再看 [doc/agent/](../doc/agent/README.md) 的原理才有落点。
> 下面第一节说为什么这样定位，第二节说每个案例的实际状态。

---

## 一、这里是干什么的

**一句话：让你在半小时内看到 LLM 应用真的跑起来。**

从零搭一个能跑的 Agent，最劝退的不是概念，是环境、依赖、API Key、版本对不上。这个目录把这层门槛先替你趟平了——装完依赖配好 `.env`，一条命令就能看到东西在动。

为什么强调"先跑"：

- **看得见的反馈才有动机**。读十篇讲 ReAct 的文章，不如看一次 Agent 真的调工具、拿结果、再决定下一步。
- **跑过才知道零件在哪**。`fast_agent_example/` 里工具、回调、评估三个目录分别对应什么，光看文档是抽象的，跑一遍就有位置感了。
- **出问题时你会知道该查什么**。跑失败时是 Key 错了、依赖缺了、还是模型不认参数——这个判断力只有踩过才有。

| 做的事 | 什么时候做 |
|---|---|
| 👍 **先跑** `fast_agent_example/` | 第一次来，想看看 LLM 应用长什么样 |
| 👍 **改一改再跑** | 想知道某个参数、某条提示词改掉会怎样 |
| 👍 **跑通后去看原理** | 有了落点再读 [`doc/agent/`](../doc/agent/README.md)，效率完全不同 |
| ❌ 别指望它教你 Agent 设计 | 那是 [`doc/agent/`](../doc/agent/README.md) 52 篇的事，这里只负责"能跑起来" |

一句话：**它的价值在"你三十秒后会看到东西动起来"，不在于代码写得多讲究。**

---

## 二、目录与现状

```
examples/
├── fast_python_example/     # LLM 开发用得到的 Python 基础（推导式/Pydantic/NumPy/Pandas）
├── fast_rag_example/        # RAG 各零件：相似度、分块、向量库、中文嵌入
├── fast_langchain_example/  # LangChain 1.x 结构化示例（chains/core/prompt + 两个可跑入口）
├── fast_agent_example/      # 完整 Agent 小项目：工具 + 回调 + LLM 评委
├── embedding_example/       # 直接用 transformers + faiss 做文本/图像嵌入与检索
└── snippets/                # 环境自检小脚本（不属测试，见下）
```

### 各案例的实际用途

| 目录 | 规模 | 值得读的部分 | 现状 |
|---|---|---|---|
| `fast_agent_example/` | 13 文件 | **最值得读**：`agent_creator.py` 的组装、`callbacks/` 的调用计数与轨迹、`evaluators/` 用 LLM 当评委 | 结构完整，可读性最好 |
| `fast_langchain_example/` | 11 文件 | `core/` 五个零件（加载/分割/嵌入/检索/解析）+ `prompt/memory.py` 的 checkpointer 用法 | 2026-11 已升级到 1.x，两个入口可跑 |
| `fast_rag_example/` | 5 文件 | `example_splitter.py`（分块）、`example_chromadb.py`（向量库） | 无 `__main__`，文件末尾直接执行；需嵌入依赖 |
| `embedding_example/` | 1 文件 | 不经过框架，直接 `transformers` + `faiss` 看嵌入与检索的底层 | 需 torch + faiss |
| `fast_python_example/` | 4 文件 | 只适合完全没写过 Python 的人；Pydantic 那个还有点用 | 独立脚本，无需依赖 |
| `snippets/` | 5 文件 | 环境自检（torch/CUDA 是否可用、nltk 数据路径、SerpAPI 是否通） | 从 `tests/` 移出：它们不是测试 |

### 怎么跑

大部分案例要求 **Python ≥ 3.10** 和 `pip install -r requirements.txt`，并在仓库根目录准备好 `.env`（`DEEPSEEK_API_KEY`）。

```bash
# Agent 小项目：从仓库根执行，模块路径是 examples.xxx
python -m examples.fast_agent_example.main

# LangChain 入口（两个独立示例）
python examples/fast_langchain_example/deepseek_chat.py
python examples/fast_langchain_example/simple_rag.py

# RAG 零件：文件末尾即执行体
python examples/fast_rag_example/example_splitter.py
```

> 嵌入相关的示例还需要额外装 `torch` / `sentence-transformers` / `faiss`，见 `requirements.txt` 底部注释。
> 跑不通时先别改代码——大概率是依赖或 API Key 的问题，`examples/snippets/` 里有对应的自检脚本。

---

## 三、跑通之后做什么

跑通只是起点。接下来通常有三个方向：

1. **改一改看会怎样** —— 最便宜的实验场。改一条提示词、换一次模型、把工具删掉一个，看输出怎么变。这比读十篇讲"温度有什么用"的文章更直接。
2. **想知道为什么这么设计** —— 去看 [`doc/agent/`](../doc/agent/README.md)。跑过之后，那里讲的取舍（为什么要有回调、为什么要评估、什么时候该拆 Agent）才有落点，不再是抽象名词。
3. **让 AI 按规矩帮你改** —— 用 [vibe-coding-workflow](https://github.com/tataCrayon/vibe-coding-workflow)，把"AI 该怎么干活"变成约束。

一个额外用法：把 demo 当作**你和 AI 对话的参照**。让 AI 生成一版，和这里对比，问"差在错误处理、状态管理、可观测性哪里"——它省掉的部分，往往就是它没告诉你的风险。

---

## 四、和教程的关系

| 资产 | 管什么 |
|---|---|
| **`examples/`（本目录）** | **快速入门**：可跑的 demo，让你先看到东西动起来 |
| [`doc/agent/`](../doc/agent/README.md) | 判断力：52 篇深度长文，讲原理与工程取舍 |
| [`doc/LLM应用开发教程汇总.md`](../doc/LLM应用开发教程汇总.md) | 外部资料索引：论文、课程、开源项目、面试 |
| [`prompt_library/`](../prompt_library/) | 可复用的提示词模板 |

顺序建议：**先跑这里 → 再读 `doc/agent/` → 然后用 `prompt_library/` 和 AI 干活**。反过来先读原理，很容易读完不知道落在哪。

案例里的代码**不随教程正文同步更新**。它记录的是那个时间点的完整写法——跑得起来比跟得上新 API 更重要。真要升级，改一个案例就够。
