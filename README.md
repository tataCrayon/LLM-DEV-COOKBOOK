# LLM-Dev-Cookbook

![LLM-Dev-Cookbook](doc/banner.png)

这是一个帮助开发者快速入门 **LLM 应用开发**的学习笔记仓库。

它不只是资料堆叠，而是四层能互相验证的资产：

| 层 | 是什么 | 在哪 |
|---|---|---|
| **判断力** | 52 篇 Agent 工程长文，讲清"为什么这么设计" | [doc/agent/](doc/agent/README.md) |
| **证据** | 39 篇论文，每篇写清解决了什么问题、用了什么方法 | [doc/papers/](doc/papers/README.md) |
| **动作** | 12 条可直接复制的提示词，带设计说明与局限 | [prompt_library/](prompt_library/README.md) |
| **快速入门** | 5 个能直接跑的 demo（Agent / RAG / LangChain），30 分钟看到效果 | [examples/](examples/README.md) |

---

# 🚦 先看这个：你现在的目的是什么

不要按目录顺序从头啃。按目的选入口：

| 你的目的 | 去哪 | 大概花多久 |
|---|---|---|
| 第一次来，想知道这仓库讲什么 | 本页往下看「学习路线」 | 3 分钟 |
| 要**系统搞懂** Agent 工程 | [doc/agent/](doc/agent/README.md) 52 篇 | 按模块看，别一次读完 |
| 要**让 AI 按高级工程师的方式干活** | [vibe-coding-workflow](https://github.com/tataCrayon/vibe-coding-workflow) —— 持续更新的工作流 | 30 秒接入 |
| 要找课程 / 开源项目 / 面试题 | [LLM应用开发教程汇总](doc/LLM应用开发教程汇总.md)（212 个链接） | 按需查 |
| 想**跟踪论文**但要先筛掉 90% | [论文雷达](doc/papers/README.md) + [工作流](doc/workflows/论文雷达.md) | 每周 10 分钟 |
| 想知道**该订哪些信息源** | [资讯来源汇总](doc/资讯来源汇总.md)（58 个源，已实测） | 一次性配置 |
| 只想读**十篇**好文 | [好文收录](doc/好文收录.md)（39 链接，含十篇必读） | 每篇 20 分钟 |
| 要**跟 Agent 说话**更有效 | [prompt_library/](prompt_library/README.md)（12 条，含明星提示词） | 复制即用 |
| 想**快速跑个 Agent demo 看效果** | [examples/](examples/README.md) —— 先跑 `fast_agent_example/` | 30 分钟 |
| 想知道这套教程**没讲什么** | [Agent 系列覆盖边界](doc/agent/覆盖边界.md) | 2 分钟，省得白翻 |

---

# 🔧 配套工作流：vibe-coding-workflow

> [**tataCrayon/vibe-coding-workflow**](https://github.com/tataCrayon/vibe-coding-workflow) · MIT · V3.2.1 · **持续更新**
>
> 一行话：**让 AI 像一个真正的高级工程师那样工作**，而不只是替你写几行代码。

这个仓库（LLM-DEV-COOKBOOK）解决的是「**你自己**懂不懂」；那套工作流解决的是「**AI 干活时守不守规矩**」。两者是一件事的两面：

| | 本仓库 | vibe-coding-workflow |
|---|---|---|
| 管什么 | 你的**判断力**：Agent 工程怎么设计、为什么这么设计 | AI 的**工作方式**：先做功课、守住边界、记住教训 |
| 形态 | 52 篇正文 + 论文/来源/提示词库 | 一套可移植的规则 + 技能 + 记忆体系，丢进任何仓库就能用 |
| 你怎么用 | 读 | 把 bootstrap 提示词喂给你的 AI |

## 它解决的是这四件事

| 你会遇到的 | 它的做法 |
|---|---|
| **AI 会忘** —— 新开一个会话就失忆，每次都要重新解释项目 | 记忆体系 + 知识资产 + 任务持久化，上下文跨会话存活 |
| **AI 会编** —— 编造不存在的类和方法，只读了一个文件就动手 | 行动前四问 + Spec 先行 + 自动化事实核验 |
| **AI 会失控** —— 反复改坏代码，或者严重过度设计 | 熔断协议 + 可逆性分级 + 上下文隔离子 Agent |
| **AI 不会长进** —— 同一个错反复犯，昨天的纠正今天就忘 | 复利学习闭环：每次纠正都沉淀成记忆或规则 |

## 30 秒接入

```bash
git clone https://github.com/tataCrayon/vibe-coding-workflow.git
```

1. 打开仓库里的 [`BOOTSTRAP.md`](https://github.com/tataCrayon/vibe-coding-workflow/blob/main/BOOTSTRAP.md)，复制里面的 **bootstrap 提示词**
2. 粘贴到你的 AI IDE（Cursor / Claude Code / 任何支持自定义规则的 Agent）
3. 它会自动：分析你的仓库 → 部署工作流文件 → 填充占位符 → 生成 `.notes/` 知识资产初稿 → 自检

**工具无关**：Cursor、Claude Code、或任何支持自定义规则的 Agent 都能用。业务耦合已被剥离，任何语言任何领域都能套。

## 它的五层架构

```
Layer 5 · EDD 与自动化     Hooks · Cron · eval pipeline      ← 自愈
Layer 4 · 循环与持久化     任务持久化 · 熔断 · 观察 · 记忆       ← 越用越聪明
Layer 3 · 能力层           64 个 Skill · 子 Agent · 编排        ← 工具箱
Layer 2 · 路由与决策       技能路由 · 知识路由 · 复杂度分流      ← 调度器
Layer 1 · 宪法             AGENTS.md · 编码规范 · 行为边界      ← 宪法
```

<details>
<summary>几个我认为真正有区别的设计（点开看）</summary>

- **行动前四问**：动手前自动检查四件事——召回历史教训 → 路由到正确的技能 → 查项目知识 → 核验代码实体真实存在。把「AI 猜」变成「AI 先做功课」。
- **Spec 先行 + 测试用例先行**：复杂任务不许直接写代码。先出经过事实核验的技术方案，再做路径验证、一致性检查、pre-mortem。配套的「测试用例先行」是——**设计阶段产出稳定的测试用例清单，编码期只跑已有测试防回归，测试类等代码定稿后再落地**，解决「测试跟着实现一起改」的慢性病。
- **12 条铁律 + L2 评审**：Stop Hook 会拉起结构化评审，对着 12 条铁律检查每次改动（异常处理、SQL 注入、身份伪造、租户隔离、凭证泄漏、幂等、资源泄漏、事务滥用、越权、线程上下文、定时任务安全）。不通过**硬拦，会话无法结束**。
- **熔断协议**：连续三次失败强制停下来重新思考。显式进度计数器 + 五级动作阶梯，同时治「反复改坏」和「搜索轰炸」两种死循环。
- **复利学习**：每次纠正触发「根因分析 → 记忆晋升评估 → 沉淀为记忆或规则」。用得越久越懂你的项目——这正是资深工程师和新手的区别：**经验会累积**。

</details>

## 文档导航

| 我想… | 去哪 |
|---|---|
| **立刻开始** | [`BOOTSTRAP.md`](https://github.com/tataCrayon/vibe-coding-workflow/blob/main/BOOTSTRAP.md) —— 复制提示词喂给 AI |
| 看中文说明 | [`README.zh-CN.md`](https://github.com/tataCrayon/vibe-coding-workflow/blob/main/README.zh-CN.md) |
| 手动部署 / 按需裁剪 | [`docs/DEPLOYMENT.md`](https://github.com/tataCrayon/vibe-coding-workflow/blob/main/docs/DEPLOYMENT.md) |
| 理解设计 | [`vibe-coding-workflow-architecture.md`](https://github.com/tataCrayon/vibe-coding-workflow/blob/main/vibe-coding-workflow-architecture.md) |
| 读 AI 的「宪法」 | [`AGENTS.md`](https://github.com/tataCrayon/vibe-coding-workflow/blob/main/AGENTS.md) |

> 上面 7 个链接 2026-12-09 实测可访问（仓库主页、中文 README、BOOTSTRAP、架构、部署、AGENTS、LICENSE 全部 200）。

---

# 🗂 其他项目

RAG、Agent 的完整实现，`doc/` 里的 system design 在入门阶段有参考价值。工作流类项目见上方 [vibe-coding-workflow](#-配套工作流vibe-coding-workflow)。

- 🌠[llm-for-python-developers](https://github.com/tataCrayon/llm-for-python-developers)🌠  
  智能问答系统（RAG）：基于用户画像的 RAG 实践。FastAPI 架构，结构清晰，`doc/system design` 有设计详情。

- 🌠[llm-for-java-developers](https://github.com/tataCrayon/llm-for-java-developers)🌠  
  使用 LangChain4j 开发的 Agent 系统。

- 🌠[easy-tune](https://github.com/tataCrayon/easy-tune)🌠  
  基于 Qwen2.5-1.5B-Instruct 的文风迁移微调框架，用 LoRA 做个性化写作风格学习。

---

# 📬 找到我

**欢迎加微信交流 AI。** 落地的坑、选型的纠结、对某个提示词或工作流的想法，都可以聊——我大概率踩过或者正在踩。

<table>
<tr>
<td width="33%" align="center">

**微信**（推荐）

<img src="doc/微信二维码.png" width="200" alt="微信二维码">

备注「AI」我优先通过

</td>
<td width="33%" align="center">

**公众号**

<img src="doc/公众号二维码.png" width="180" alt="公众号二维码">

想先看内容再加微信的话

</td>
<td width="33%" align="center">

**CSDN**

[![CSDN：tataCrayon](https://img.shields.io/badge/CSDN-tataCrayon-fc5531?style=for-the-badge&logo=csdn&logoColor=white)](https://blog.csdn.net/mdwsmg)

[tataCrayon ｜ 啾啾](https://blog.csdn.net/mdwsmg)

</td>
</tr>
</table>

**聊什么**：Agent 怎么落地、Prompt 怎么写才不用返工、工作流值不值得搭、某个模型/框架该不该选。这些我都在真实项目里折腾过，能聊具体的。

**不太能帮的**：代写代码、免费做技术方案评审、要现成的商业项目源码。

> CSDN 上是我早期写的入门系列（`LangChain 快速筑基`、`RAG 轻松通`、`Agent 轻松通`、Prompt 系列），适合刚开始动手的人。公众号发同一套内容的整理版和后续更新。



# 😺学习路线

LLM 应用开发学习路线参考如下（点图看大图，原图 4977×8751）：

[![LLM 应用开发学习路线](doc/学习路线-缩略.png)](doc/学习路线.png)


---

# 🚀 项目特色

*   **🧠 判断力优先**：52 篇 Agent 工程长文讲的是"为什么这么设计"，不是"照着敲一遍"。AI 能替你写代码，替不了你做取舍。

*   **🔍 每个结论都有出处**：39 篇论文、58 个信息源、39 篇好文，全部逐条核验过。写"经实测"的地方就真的测过，没测的会明写"未核验"。

*   **⚙️ 资产由脚本维护，不靠自觉**：论文目录、来源清单、提示词库各有一套 `check` / `index`，加上 78 条单测。目录表和文件对不上会直接报错，不靠人眼看。

*   **🔧 配套可落地的工作流**：除了读，还有 [`vibe-coding-workflow`](https://github.com/tataCrayon/vibe-coding-workflow) —— 把"AI 该怎么干活"写成约束、技能和记忆，丢进任何仓库就能用。这个是持续更新的主线。

*   **🌱 持续更新，但不是靠添加**：目标是入门到进阶。2026-11 起示例代码已升级到 **LangChain 1.x**（`create_agent` + LCEL + LangGraph），旧版 0.x 的 `AgentExecutor`/`LLMChain` 已淘汰。**这个仓库的更新常常是删东西**——删掉过时章节、合并重复文件、把假话改成"未核验"。



# 📂 项目结构

本项目结构如下：
```txt
├── data/ # 存放原始数据文件 (如 .pdf, .txt)
│
├── doc/ # 存放学习资料、设计文档、参考链接等 !!!CORE!!!
│ ├── agent/ # Agent 系列 52 篇正文（10 模块）+ 覆盖边界说明
│ ├── papers/ # 论文雷达：一张表，按九类分组、组内时间倒序
│ ├── workflows/ # 学习相关工作流（论文雷达 / 来源雷达 / 提示词馆长）
│ ├── 好文收录.md # 论文之外的好文/博客/Wiki，逐条核验过
│ ├── 资讯来源汇总.md # 长期跟踪的信息源
│ ├── 学习路线.png # 学习路线图原图（4977×8751）
│ ├── 学习路线-缩略.png # README 用的缩略图
│ ├── banner.png # 仓库横幅
│ ├── 微信二维码.png # 作者微信（交流 AI）
│ └── 公众号二维码.png # 作者公众号
│
├── examples/ # 可直接跑的入门 demo（Agent / RAG / LangChain）
│ ├── fast_agent_example/ # 结构最完整的 Agent 小项目 (LLM+工具+回调+LLM评估)
│ ├── fast_langchain_example/ # LangChain 1.x 结构化示例
│ │ ├── chains/ # 业务逻辑链的具体实现
│ │ ├── core/ # 应用核心组件 (加载器、切分器、嵌入等)
│ │ └── prompt/ # 提示词模板管理
│ ├── fast_rag_example/ # RAG 各组件：相似度、分块、向量库、中文嵌入
│ ├── fast_python_example/ # LLM 开发用得到的 Python 基础
│ ├── embedding_example/ # 不经过框架，直接用 transformers/faiss 做嵌入与检索
│ └── snippets/ # 环境自检小脚本（torch/nltk/SerpAPI）
│
├── prompt_library/ # 提示词库 12 条：一条一文件，带设计说明与实测记录
├── scripts/ # 三个工具脚本：paper_radar / source_radar / prompt_radar
├── tests/ # 自动化测试用例（pytest）
├── .agents/skills/ # 三个配套 Skill（paper-radar / source-radar / prompt-librarian）
├── .env # 环境变量示例文件 (请复制为.env并填入您的密钥)
├── .gitignore # Git忽略文件配置
└── README.md
```

- examples  
**快速入门 demo**：5 个能直接跑起来的案例，装完依赖配好 `.env` 就能看效果。别先读文档，先跑 [`fast_agent_example`](examples/fast_agent_example/main.py)，30 分钟能看到一个完整 Agent 在动。
  
  - fast_agent_example：**先跑这个**。工具 + 回调 + 评估 + 失败处理四样齐全（都做了简化）。  
  - fast_langchain_example：2026-11 已升级到 LangChain 1.x（`create_agent` + LCEL + LangGraph），`deepseek_chat.py` 与 `simple_rag.py` 可直接跑。  
  - fast_rag_example / embedding_example / fast_python_example：零件级示例，需要嵌入依赖时见 requirements.txt 底部说明。

- prompt_library  
提示词库。**一条提示词一个文件**，每份都写清「什么时候用 / 为什么要这么写 / 已知局限 / 实测记录」，不是一堆裸文本。12 条：学习路径、Anki 卡片（拆成"主题生成"与"问答转换"两版）、代码审查、需求澄清、Agent 工具描述、Agent 评估用例、RAG 抗幻觉、元提示词改写，以及 **3 条有明确作者的明星提示词**（附逐字英文原文）。
目录由脚本生成：`check` 校验结构，`index` 重排目录表，`stars` 抓明星提示词候选池。收录口径见 [prompt_library/README.md](prompt_library/README.md)；去哪找、怎么判真假见 [明星提示词来源](prompt_library/明星提示词来源.md)；流程见 [Skill](.agents/skills/prompt-librarian/SKILL.md)。原理在 [doc/agent/1.2-Prompt-Engineering系统化.md](doc/agent/1.2-Prompt-Engineering系统化.md)。

- doc/papers  
推荐论文目录（Agent 方向）。**只有一个文件**：[`doc/papers/README.md`](doc/papers/README.md)，一张分九类、组内时间倒序的表格，每行写清「解决了什么问题 / 用了什么方法 / 对落地有什么用」。  
目录用脚本维护：`python scripts/paper_radar.py fetch --feeds cs.AI,cs.CL,cs.MA,cs.SE` 抓候选，写作口径见 [论文雷达工作流](doc/workflows/论文雷达.md) 与 [Skill](.agents/skills/paper-radar/SKILL.md)。

- doc/workflows  
学习相关工作流：把"追论文/读论文/沉淀结论"变成每周能跑的动作，而不是一次性热情。

- doc/好文收录  
论文之外的短名单：官方工程博客、大厂踩坑记录、知识 Wiki、精选教程。**39 个链接**，其中「必读十篇」覆盖从选型到上线的完整链路，每条都写明「读它拿到什么」，链接已逐条实测。和 [LLM应用开发教程汇总](doc/LLM应用开发教程汇总.md)（212 个链接的大而全索引）分工不同：那边是"都有什么"，这边是"只读十篇读哪十篇"。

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
> 嵌入相关的示例（`examples/fast_rag_example/example_embedding_zh.py`、`examples/embedding_example/`、`examples/fast_langchain_example/simple_rag.py`）
> 还需要 PyTorch 与 sentence-transformers，见 requirements.txt 底部的"嵌入/深度学习可选依赖"说明。

## 4. 配置环境变量

您需要一个地方存放API密钥等敏感信息，即创建一个`.env`文件。

```bash
# .env示例文件
DEEPSEEK_API_KEY="sk-xxx"
```

> 教程中的联网搜索 Agent 使用 DuckDuckGo（免费、无需密钥）。
> `SERPAPI_API_KEY` 仅 `examples/snippets/serp_test.py` 的对比脚本需要，可选。

## 5. 可选：跑一下文档工具链

论文目录、来源清单、提示词库这三份资产都有脚本维护，**不需要装任何额外依赖**（纯标准库）：

```bash
# 提示词库：校验结构 + 重排目录表
python scripts/prompt_radar.py check
python scripts/prompt_radar.py index

# 论文雷达：校验目录格式（离线，不联网）
python scripts/paper_radar.py check

# 来源雷达：体检链接（联网，失败会走代理；--offline 只查格式）
python scripts/source_radar.py check --offline
```

改完任何一份文档资产，跑对应的 `check`。它们会告诉你哪里缺字段、哪个链接死了、目录表和文件对不上。
**目录表一律由脚本生成，不要手改**——手改的表和文件早晚会不一致，这是这套仓库反复验证过的事。

想跑单测：

```bash
pip install pytest
python -m pytest tests/ -q
```

# 📖 快速跑个 demo

**别先读文档，先跑起来看效果。** 这里 5 个可跑案例，30 分钟内能跑完最关键的那个。

```bash
pip install -r requirements.txt   # 装依赖
# 仓库根目录建 .env，填 DEEPSEEK_API_KEY=sk-xxx（见上面第 4 步）

python -m examples.fast_agent_example.main   # ← 先跑这个：一个完整 Agent
```

| 想跑什么 | 命令 | 看什么 |
|---|---|---|
| **完整 Agent**（工具 + 回调 + 评估） | `python -m examples.fast_agent_example.main` | 终点：它怎么调工具、怎么被评估 |
| LangChain 1.x 对话 | `python examples/fast_langchain_example/deepseek_chat.py` | `create_agent` 长什么样 |
| LangChain 1.x RAG | `python examples/fast_langchain_example/simple_rag.py` | 一条完整的检索→生成链路 |
| RAG 零件（分块/向量库/相似度） | `python examples/fast_rag_example/example_splitter.py` | 每一块单独在做什么 |
| 嵌入底层（不用框架） | `python examples/embedding_example/embedding_test.py` | transformers + faiss 怎么配合 |

> 跑不通九成是**依赖或 API Key** 的问题，不是代码问题。`examples/snippets/` 里有对应的自检脚本（torch 是否可用、nltk 数据路径、SerpAPI 是否通）。

## 跑完之后

跑通了才知道每个零件在干什么，再去看原理就有的放矢：

1. **想知道为什么这么设计** → [doc/agent/](doc/agent/README.md)，52 篇讲取舍
2. **想改一改看会怎样** → 直接改 demo，AI 生成的新版本也可以拿来和它对比
3. **想让它按规矩干活** → [vibe-coding-workflow](https://github.com/tataCrayon/vibe-coding-workflow)

> 这批案例写于 2025 年，2026-11 已升级到 LangChain 1.x。**它们不是教材主干**——主干的判断力在 [doc/agent/](doc/agent/README.md)，这里负责让你在 30 分钟内看到东西真的跑起来。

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