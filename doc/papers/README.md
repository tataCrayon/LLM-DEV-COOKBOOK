# 论文推荐目录 · Paper Radar

> 只收与 **Agent 落地应用** 有关的论文：每条写清「解决了什么问题 / 用了什么方法 / 对工程有什么影响」。
> 这份文件既是索引也是真相源；用 `python scripts/paper_radar.py add` 追加，脚本会按类型分组、组内时间倒序。
>
> 最后更新：2026-12-02 ｜ 共 39 篇 ｜ 按类型分组，组内时间倒序

## 类型导航

| 类型 | 篇数 | 覆盖范围 |
|---|---|---|
| [基础范式](#basics) `basics` | 6 | 推理-行动循环、反思、搜索、自主探索——解释 Agent 为什么长成今天这样 |
| [脚手架与循环](#harness) `harness` | 6 | Harness/Loop 工程：状态管理、预算路由、终止判据、模型与脚手架的贡献划分 |
| [上下文工程](#context) `context` | 2 | 压缩、长上下文、把跨轮状态从对话历史里搬出来 |
| [工具与协议](#tool) `tool` | 3 | function calling、MCP、代码即动作、工具修复与治理 |
| [多 Agent](#multi-agent) `multi-agent` | 3 | 编排、协作基准、失败模式 |
| [记忆与 RAG](#memory) `memory` | 6 | 长期记忆、检索增强、知识图谱 |
| [评估与基准](#eval) `eval` | 7 | benchmark、LLM 当评委、任务成功率之外的指标 |
| [安全与可控](#safety) `safety` | 1 | 权限边界、越权、注入、护栏 |
| [训练与推理](#training) `training` | 5 | RL 后训练、推理时算力、小模型策略 |

## 最近收录

- `2026-11-30` [Model or Scaffold? Decomposing the Ability of AI Coding Agents with Explanatory Item Response Theory](https://arxiv.org/abs/2611.41619) · 脚手架与循环
- `2026-11-30` [OmniMemBench: Towards Scalable Evaluation of Long-Term Omni-Modal Agent Memory](https://arxiv.org/abs/2611.41580) · 记忆与 RAG
- `2026-11-30` [SuffiCE: Densifying Supervision for Context Compaction in Agentic Reinforcement Learning](https://arxiv.org/abs/2611.41420) · 训练与推理
- `2026-11-30` [Everything Is a Commit: git-harness, a Git-Native Coding Agent Harness](https://arxiv.org/abs/2611.40368) · 脚手架与循环
- `2026-11-30` [Scaffold, Fill, Verify: An Industrial Experience Report on Agentic Generation of Integration Pipelines](https://arxiv.org/abs/2611.40322) · 脚手架与循环
- `2026-11-29` [A Data-Isolated Agent Harness for Analytical Workflows](https://arxiv.org/abs/2611.39978) · 脚手架与循环
- `2026-11-29` [Measure Then Revise: Budgeted Compute Routers From a Harness Self-Improvement Loop](https://arxiv.org/abs/2611.39968) · 脚手架与循环
- `2026-11-29` [How Harnesses Reshape Agentic Search: Training Stateless Large Reasoning Models for Stateful Search](https://arxiv.org/abs/2611.39796) · 上下文工程

---

## 基础范式 `basics`

推理-行动循环、反思、搜索、自主探索——解释 Agent 为什么长成今天这样。

| 日期 | 论文 | 结论（问题 / 方法 / 落地） |
|---|---|---|
| 2024-02-01 | [Executable Code Actions Elicit Better LLM Agents](https://arxiv.org/abs/2402.01030) | 主流 agent 用 JSON 或文本描述动作，动作空间被预定义工具限死，也无法在一次动作里组合多个工具。CodeAct 直接把动作统一成可执行的 Python 代码，配合解释器执行、并根据新观察在多轮里动态修正或发起新动作。它回答的是「动作空间该怎么设计」——用一门通用语言当动作空间，表达力和组合性都更高；这也是后来 code-as-action 系列与代码解释器型 agent 的理论起点。 工程上这意味着：如果你的 agent 只能调预定义工具，遇到需要组合、循环、临时计算的任务就会卡死；把动作空间换成代码加解释器，是提升通用性最省事的一步，代价是沙箱与权限要重做。 |
| 2023-10-06 | [Language Agent Tree Search Unifies Reasoning Acting and Planning in Language Models](https://arxiv.org/abs/2310.04406) | 把 MCTS 搬进语言 agent：在推理-行动的空间上做树搜索，用 LM 自身当价值函数，配合自我反思做探索与回溯。它回答的是「单条链式执行会走偏，能不能搜索」这个问题——允许多次尝试、允许走错后回退。落地启示是「多试几条路径再选」在推理型 agent 上确实优于单链，代价是算力；这一条与后来的 test-time scaling 研究是同一条线上的两端。 |
| 2023-05-25 | [Voyager: An Open-Ended Embodied Agent with Large Language Models](https://arxiv.org/abs/2305.16291) | 在 Minecraft 里做终身学习 agent，三个部件：自动课程（持续生成有挑战的目标）、可增长的技能库（把行为写成可执行代码并复用）、迭代提示（吃环境反馈、执行错误和自检来改代码）。它证明的关键一点是「技能以可执行代码形式沉淀下来，就能越用越多」，且全靠黑盒调用 GPT-4、不微调。落地启示直指今天 Skill / 工具库的设计：能力应该沉淀成可检索、可组合、可执行的资产。 |
| 2023-05-17 | [Tree of Thoughts: Deliberate Problem Solving with Large Language Models](https://arxiv.org/abs/2305.10601) | 指出 token 级从左到右解码在需要前瞻、探索、早期决策权重很高的任务上会失效。ToT 让模型在「思维」这一级上展开多分支，可以在中间步骤停下来评估、回退、再选路径，把推理变成搜索问题。落地价值在于它是「让模型先列方案再决策」的原始依据，也是后来所有 planner 型 agent 的上游——把决策点从一次生成拆成多次可评估的选择。 |
| 2023-03-20 | [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366) | Agent 很难从试错里快速改进，而传统 RL 需要大量样本和昂贵的微调。Reflexion 的做法是不动权重、只用语言反馈：agent 把任务反馈转成一段自我反思，存进情景记忆，下一轮靠这段文字改变决策。落地意义在于它给出了「不训练也能让 agent 变强」的最小闭环——今天很多系统的失败重试、经验回写、教训库，本质都是这条路线的工程化。 |
| 2022-10-06 | [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) | 它回答了一个当时没人拆开的问题：推理（CoT）和行动（调用工具、与环境交互）一直被当成两件事研究。ReAct 让模型交替生成推理轨迹和任务动作——推理负责归纳、跟踪、更新计划和处理异常，动作负责从知识库或环境取回新信息。落地影响是定义了今天几乎所有 Agent 骨架的基本形状：思考-行动-观察的循环，以及在轨迹里显式写出「我要做什么、观察到什么」，而不是让模型一步给出结论。 |

## 脚手架与循环 `harness`

Harness/Loop 工程：状态管理、预算路由、终止判据、模型与脚手架的贡献划分。

| 日期 | 论文 | 结论（问题 / 方法 / 落地） |
|---|---|---|
| 2026-11-30 | [Model or Scaffold? Decomposing the Ability of AI Coding Agents with Explanatory Item Response Theory](https://arxiv.org/abs/2611.41619) | 排行榜只报一个 resolve rate，答不出「这分是模型的还是脚手架的」。作者把它形式化成交叉分类题目反应模型：模型、脚手架、模型×脚手架作为交叉随机效应，题目是随机项，拟合广义线性混合模型做方差划分。在 SWE-bench Verified 的 166 次运行与 Terminal-Bench 2.0 的 143 次运行上，模型与脚手架能交叉比较的样本里，模型占能力方差 81%–91%、脚手架 5%–14%、交互 4%–5%。另给了一个省钱结论：自适应测试用 25 题即可恢复全量榜单能力，相关 0.98。 落地含义：谈「要不要重写脚手架」之前先问「换个更强的模型能不能到」，预算优先级应该反过来；评测侧可以直接用 25 题的精简集进 CI，把选型成本压到每周可承受。 |
| 2026-11-30 | [Everything Is a Commit: git-harness, a Git-Native Coding Agent Harness](https://arxiv.org/abs/2611.40368) | 生产级 coding harness 会各自重造五套版本控制的局部：会话树、文件快照、上下文压缩、子 agent 工作区、记忆目录。五套存储各写各的日志，于是回滚文件会让对话历史错位，重写 prompt 前缀会让 KV-cache 失效。git-harness 把这五类状态统一成隔离 namespace 里的不可变 Git 对象，换来会话与代码的原子回滚、append-only 的 prompt 前缀、压缩历史的精确召回、以及单文件 bundle 复现。Terminal-Bench v2.1 89 题上与基线 Pi 打平（79 vs 76，p=0.549），耗时 68.5s vs 72.9s，API 成本低 16%，Git 开销中位 0.55%。 所以自研 harness 时先做一次状态存储清点：只要状态真相超过一份，回滚就一定有不同步窗口；把五套收成一套不可变对象是最省力的收敛路径，Git 只是其中一种实现。 |
| 2026-11-30 | [Scaffold, Fill, Verify: An Industrial Experience Report on Agentic Generation of Integration Pipelines](https://arxiv.org/abs/2611.40322) | 企业集成平台要把一段 JSON DSL 生成成可执行 pipeline，原来的做法是「一个 agent 写完整产物 + 循环验证修复」。作者改成三段式：强模型先出控制流骨架、确定性代码修骨架形状，小模型并行填每一步，平台校验器 + 真实引擎的 mock 执行驱动纠错回路，并把每个错误路由回出错的那一步。两轮相隔三周的对照：单例成本降 49.3% / 74.2%，构建时间降 41.0% / 61.9%。落地价值在于它把「骨架」和「填充」拆给不同强度的模型，是成本工程里可以直接抄的分工。 |
| 2026-11-29 | [A Data-Isolated Agent Harness for Analytical Workflows](https://arxiv.org/abs/2611.39978) | 解决「用外部托管的模型做分析，但数据和结果必须不出本地」这个合规死结。做法是把「构造分析流程」和「在私有数据上执行」彻底切开：一个模型角色与用户对话确定任务，另一个只对空库（按已批 schema 建）试工具调用；宿主把产出所选结果所需的操作冻结成参数化 pipeline，之后在私有数据上执行、出报表、导出都不再需要模型调用；第三类模型无工具权限，只负责小改。整条流程可审阅可复用，作者用国际象棋库做案例，通过 MCP 和 Skills 挂领域工具而不改 harness 本身。 |
| 2026-11-29 | [Measure Then Revise: Budgeted Compute Routers From a Harness Self-Improvement Loop](https://arxiv.org/abs/2611.39968) | 给「harness 自我改进」泼了一盆冷水：75 次全循环、966 个 harness、44.5 万轮 τ-bench 对话，在未见任务上，靠 prompt 写指南和执行护栏带来的提升只有 -3.0 到 +0.2 个百分点，基本等于没有。真正能泛化的是用 Python 写的算力路由器（按难度动态分配推理强度），95.6% 超过初始 harness；但 60.6% 会超 token 预算。作者的办法是「先测量再修订」：用各推理档的实测 token 消耗去改路由器而不是丢弃它，预算违规从 38/72 降到 2/72，浪费的搜索轮次减少 53%。 落地含义：把 prompt 当作改进手段去改 harness，收益接近零；值得投的是写成代码的确定性组件（路由器、校验器）。另外预算类改动必须先测量再修订，直接按违规率丢弃会丢掉本来能泛化的组件。 |
| 2026-11-28 | [What Compact MoE Models Reveal About Coding Harnesses](https://arxiv.org/abs/2611.38385) | 同一个模型在不同 coding harness 里表现差很多，而分数相近往往掩盖了「解出的根本不是同一批题」。作者用 4 个紧凑 MoE 模型（Qwen3-Coder-30B、Nemotron-Nano-3-30B、gpt-oss-20b、Gemma-4-26B）在 413 个 SWE-bench-Live 多语言 issue 上跑 Codex CLI、OpenCode、mini-SWE-agent、SWE-agent 和 DeepSeek harness，做共同队列核对：每个模型、每个 harness 都有独占的成功题。例如 Qwen 在 DeepSeek harness 解 100 题、在 SWE-agent 解 101 题，重叠仅 63 题。落地含义：拿单 harness 的分数选模型会系统性高估或低估。 |

## 上下文工程 `context`

压缩、长上下文、把跨轮状态从对话历史里搬出来。

| 日期 | 论文 | 结论（问题 / 方法 / 落地） |
|---|---|---|
| 2026-11-29 | [How Harnesses Reshape Agentic Search: Training Stateless Large Reasoning Models for Stateful Search](https://arxiv.org/abs/2611.39796) | 模型每次调用都是无状态的，而多轮检索需要攒证据，现在的通法是把历史对话一路带下去，结果越长的上下文越把早期证据埋掉，模型每步都要自己重建「查到哪了」。H-Search 把状态搬出对话历史：每次调用只 condition 在当前结构化状态上，跨轮依赖靠显式状态转移保留，于是「一次决策」既是执行单位也是监督单位。训练用 harness 内的 on-policy 自蒸馏，冻结的初始模型拿「证据覆盖度 / 终止就绪度」这些特权信息给 token 级稠密指导，推理时这些特权信息不存在。27B 主干在 5 个 Wikipedia 开放域检索基准上平均召回 79.8%，领先同主干基线至少 11.2 个点。 落地启示：即使不做训练，只把中间进度从消息历史搬到显式状态对象，也能缓解「长对话里忘了查到哪」；顺带把终止条件外置成可检查字段，比在 prompt 里写「完成后请停止」可靠得多。 |
| 2026-11-28 | [Wait...what was I doing? A Case Analysis of How Compaction Methods Shape a Coding Agent's Continuity in Task and Metacognitive Stance](https://arxiv.org/abs/2611.38421) | 它问的不是「压缩后还答得对不」，而是「压缩后 agent 还在做原来那件事吗」。在 Pi 编码 harness 里对比三种压缩器，每次 35 次重跑：作者自研的透明压缩（TC）显著更常延续压缩前的做法，而完全不压缩时 15/15 全部延续——后者给这个「任务连续性」测量提供了上界。落地含义：评估压缩方案不能只看答案准确率，要单设一个「压缩后是否改道」的指标；改道往往表现为 agent 放弃原方案、转而做 workaround，这种损失在传统 benchmark 上完全看不见。 |

## 工具与协议 `tool`

function calling、MCP、代码即动作、工具修复与治理。

| 日期 | 论文 | 结论（问题 / 方法 / 落地） |
|---|---|---|
| 2026-11-28 | [Repairing Model Context Protocol Software: Fix Patterns, Benchmark, and Agent Evaluation](https://arxiv.org/abs/2611.39113) | MCP server 坏了，agent 的表现会以一种误导性的方式崩塌——看起来像模型不会用工具，其实是工具自己坏了。作者把 221 个有已验证修复的 issue 中的 197 个，用开放式编码与亲和图归成 10 个修复组、60 种动作模式（中位改动 2 个文件、59 行），再从另一批 bug report 造出 MCP-RepairBench：25 个仓库、60 个真实修复任务，钉死坏版本与好版本，配行为级评估器和可离线复现环境。带评估器反馈的 MCP-aware 修复 agent 首次修好 34 个、三次内 41 个，同模型同预算基线只有 18 和 26；剩余失败集中在配置、打包、响应格式的精确要求、跨文件协同。 落地含义：修工具的 agent 强弱不在模型，在有没有评估器——34 对 18 的差距就是「能看到测试结果」。另外那四类高残留失败（配置、打包、响应格式、跨文件协同）恰好是单测覆盖不到的，写 MCP server 时要优先补验证。 |
| 2023-07-31 | [ToolLLM: Facilitating Large Language Models to Master 16000+ Real-world APIs](https://arxiv.org/abs/2307.16789) | 开源模型在工具使用上明显落后于闭源模型，根源是指令微调集中在基础语言任务、忽视了工具域。ToolLLM 是一套覆盖数据构造、模型训练、评估的通用框架：用 ChatGPT 自动造出 ToolBench 指令微调数据，覆盖 16000+ 真实 API，并配套评估方法。落地意义在于它把工具使用从「提示技巧」变成了有数据集、有训练配方、有评测的工程问题。 |
| 2023-02-09 | [Toolformer: Language Models Can Teach themselves to Use Tools](https://arxiv.org/abs/2302.04761) | 模型能靠几个例子学会任务，却在算术、事实查询这类简单功能上翻车，而这些恰恰是更小的专用工具擅长的。Toolformer 让模型自监督地学会决定调哪个 API、什么时候调、传什么参数、怎么把结果并入后续预测，每个 API 只需少量示范。落地意义是把「什么时候该用工具」从提示词工程变成了可学习的能力，是工具调用训练侧的开山工作。 |

## 多 Agent `multi-agent`

编排、协作基准、失败模式。

| 日期 | 论文 | 结论（问题 / 方法 / 落地） |
|---|---|---|
| 2026-11-28 | [SWE-Team-Bench: Benchmarking Coding-Agent Teams over Personal Workspaces](https://arxiv.org/abs/2611.38759) | 真实组织里一个改动要过评审、审批、测试，每个人手里都握着实现者看不到的事实和约束；但现有 coding agent benchmark 只评单个 agent 的 patch。作者把 SWE-bench 的 issue 改写成 250 个团队场景，4–5 个 agent 分别扮演不同用户，证据、工具、审批权分散在各自的私有文件、数据库与策略里，覆盖五种所有权原型。每次运行按三条互不门控的轴打分：官方 harness 上的任务成功、必需工作流的完成度、owner 约束的满足度。结论很硬：分布式所有权依然很难——团队经常把 patch 一路带过评审、限定审批和测试，最后被官方 harness 判失败。 落地含义：如果你的多 agent 系统里「审批」只是 prompt 里的一句要求，那它大概率会被绕过；权限必须做成系统层面的强制门，而不是 agent 之间的礼貌约定。 |
| 2025-03-17 | [Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657) | 多 Agent 系统被大量采用，但在主流 benchmark 上的增益往往很小，而没人系统解释过为什么。作者收集 7 个流行 MAS 框架的 1600+ 条标注轨迹（MAST-Data），用严格分析构建出第一个 MAS 失败分类学（MAST），把失败模式归到系统设计与协作层面，而不是笼统的「模型不行」。落地价值在于它给了上线前的一次自检清单：先按 MAST 的失败类别检查你的拓扑，再谈调模型。 |
| 2023-08-16 | [AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation](https://arxiv.org/abs/2308.08155) | 把多 Agent 应用的基础设施定义在「可定制、可对话的 agent 之间互相对话」上：每个 agent 可以是 LLM、人、工具的组合，交互行为可以用自然语言也可以用代码来编排。它回答的是「多 agent 系统该怎么搭」这个基础设施问题——不是指定一种拓扑，而是提供可编程的对话原语。落地影响是 2023–2025 年多 agent 框架的主流抽象，以及后来对「对话即编排」这个选择的持续争论。 |

## 记忆与 RAG `memory`

长期记忆、检索增强、知识图谱。

| 日期 | 论文 | 结论（问题 / 方法 / 落地） |
|---|---|---|
| 2026-11-30 | [OmniMemBench: Towards Scalable Evaluation of Long-Term Omni-Modal Agent Memory](https://arxiv.org/abs/2611.41580) | 跨天、跨月的多模态 agent 要记住的不只是说过的话，还有看过、听过、播放过的东西，而现有记忆 benchmark 模态覆盖窄、又常用总分把「检索错」和「生成错」搅在一起。作者造了 OmniMemBench：多会话对话交错图片、音频、视频，103 个角色、6655 个问答、8 类任务、4 个上下文层级，并用一条防泄漏流水线剔除纯文本模型只靠对话就能答对的题。两个 LLM 评判的检索指标（线索覆盖率、条目相关性）打的是检索到的内容而不是条目 ID，于是 RAG 与记忆系统能在同一把尺子上诊断；再靠注入无关会话把上下文从 128K 拉到 1M 而保持证据与答案不变。 落地含义：记忆系统的评测要能把「检索错」和「生成错」分开——用总分会让你永远不知道该修哪一层；线索覆盖率加条目相关性这类不依赖条目 ID 的指标，可以直接套到自己系统的离线评测上。 |
| 2025-02-17 | [A-MEM: Agentic Memory for LLM Agents](https://arxiv.org/abs/2502.12110) | 现有 agent 记忆系统多停在「能存能取」，缺组织能力，结构固定也难以跨任务适配。A-MEM 按 Zettelkasten 卡片盒方法做动态索引与链接：新记忆进来时自动生成结构化属性并与既有记忆建立关联，形成可演化的知识网络。落地意义是把记忆从「向量库 + top-k」推进到「agent 自己维护的知识结构」，代价是需要额外的组织调用与一致性维护。 |
| 2025-01-15 | [Agentic Retrieval-Augmented Generation: A Survey on Agentic RAG](https://arxiv.org/abs/2501.09136) | 传统 RAG 是静态工作流，缺少多步推理与复杂任务管理所需的适应性。这篇综述把 Agentic RAG 定义为把自主 agent 能力嵌入检索流程，并系统整理了路由、多源、反思、多 agent 协作等范式谱系。落地价值在于它是这个方向的目录式参考——做 RAG 架构选型时可以先按它的分类定位自己在哪一格，再决定要不要往 agentic 走。 |
| 2024-04-24 | [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130) | 标准 RAG 在「整个语料讲什么主题」这类全局问题上会失效，因为这本质是查询聚焦的摘要任务而不是检索任务；而既有的摘要方法又扩展不到 RAG 语料的量级。GraphRAG 先用 LLM 抽出实体与关系建图、做社区检测并生成分层摘要，查询时按社区粒度取用。落地价值在于它把「局部事实问答」和「全局主题概览」这两类需求分开处理，是企业知识库最常被问到的那类问题的标准解。 |
| 2023-10-17 | [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511) | RAG 的通病是不管检索是否必要、段落是否相关，都固定取若干篇塞进去，这会降低模型的通用性甚至引入错误。Self-RAG 让模型自己决定何时检索、并对检索到的内容和自己的生成做自我评判（是否相关、是否有支撑），用反思标记驱动流程。落地启示：检索应该是一个由 agent 判断的决策，而不是流水线上固定的一步——今天 agentic RAG 的「反思-重检」循环就是这条路的延伸。 |
| 2023-10-12 | [MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560) | 上下文窗口限制了长对话与长文档分析。MemGPT 借操作系统的分层存储思想提出「虚拟上下文管理」：在快慢两级记忆之间搬运数据，让模型在有限窗口里表现得像拥有更大内存，并用中断来管理模型与用户之间的控制流。落地意义是它定义了长期记忆系统的标准形态——不是「更大的窗口」，而是「分层的记忆加上主动的换入换出」。 |

## 评估与基准 `eval`

benchmark、LLM 当评委、任务成功率之外的指标。

| 日期 | 论文 | 结论（问题 / 方法 / 落地） |
|---|---|---|
| 2026-11-29 | [Agent Skills Under Change: A Lifecycle Benchmark and Coordinate-Guided Updates](https://arxiv.org/abs/2611.39662) | Agent 攒下的 Skill 会随事实、工具、策略变化而过期，但修好今天的失败常常悄悄弄坏正常行为，还会把错误传播到后续任务——这是一种没人系统测过的债。作者提出 LifecycleSkillBench：成对环境变更与受影响/受保护任务，跟踪更新后的恢复、保持与错误传播；配套的 CoordinateClosure 从事实、接口、执行边界、策略四个维度定位改动、查依赖，结合公开修复反馈与执行回放决定是否采纳。受控实验里，坐标化补丁把首次状态检查通过率从 68.8% 提到 98.4%（Qwen3.7-Plus）、76.6% 到 85.9%（GLM-5.2）。 |
| 2026-11-28 | [Beyond Task Success: A Tool-Use Agent Efficiency Benchmark](https://arxiv.org/abs/2611.38972) | 同样是审一张报销单，可以一次性看完几张收据，也可以反复在「读证据」和「做计算」之间来回切——两者都可能结论正确，但组织外部工作的方式完全不同。作者做了 TAE-Bench：191 个多模态任务，在统一的 base harness 与工具环境下评最终正确性和证据获取过程，每个任务配一张证据图（事实、中间结果、必需状态）和可执行谓词，允许不同的工具调用顺序。测了 27 个前沿模型，能分开能力、厂商相关的工具偏好、执行组织三类差异；同一厂商的模型在共同解出的题上工具组合更相似，而同族不同变体的调用组织可能差别很大。 落地含义：只测最终正确率会把「绕远路但答对」和「高效组织工作」混为一谈；评估工具型 agent 时应该同时记录证据获取路径，否则你优化出来的可能是一套昂贵的正确。 |
| 2024-06-17 | [tau-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](https://arxiv.org/abs/2406.12045) | 已有 benchmark 不测 agent 与用户的交互，也不测它是否遵守领域规则，而这两件事是能否上生产的关键。τ-bench 让用户（由 LLM 扮演）与持有领域 API 和策略文档的 agent 做动态对话，用对话结束时的数据库状态与目标状态比对来判分，并提出 pass^k 衡量多次试验下的可靠性。落地启示很直接：单次成功没用，要问「同一任务连做 k 次成功几次」——这是生产可用性的真实口径。 |
| 2024-04-11 | [OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments](https://arxiv.org/abs/2404.07972) | 现有 benchmark 要么没有可交互环境，要么局限在单个应用或领域，反映不出真实电脑使用的复杂与多样。OSWorld 是第一个可扩展的真实计算机环境，支持 Ubuntu/Windows/macOS 上的任务搭建、执行式评测与交互学习，任务覆盖多应用协同与跨文件操作。落地价值在于 computer-use 类 agent 有了统一的真机评测基准，也是「用执行结果而不是截图相似度打分」的代表。 |
| 2023-10-10 | [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](https://arxiv.org/abs/2310.06770) | 为了评测下一代模型，需要一个真实、可持续、足够难的软件工程测试床。SWE-bench 收集 12 个流行 Python 仓库的 2294 个真实 issue 及其对应 PR，要求模型读代码库加 issue 描述后改动代码通过测试。它定义了「用真实 issue 而不是人造函数题」来评测 coding agent 的范式，也是今天所有 coding agent 榜单（含 Verified 变体）的父本；落地含义是这类评测天然奖励会读仓库、会跑测试、会多步调试的系统。 |
| 2023-07-25 | [WebArena: A Realistic Web Environment for Building Autonomous Agents](https://arxiv.org/abs/2307.13854) | 此前的 web agent 多在简化合成环境里训练和评测，与真实网站脱节。WebArena 搭了一个可复现的环境：四个常见域的完整可用网站（电商、社交论坛、协同开发、内容管理），并配上地图、用户手册等外部知识库，任务由人写、用功能正确性判分。落地意义是它把「网页 agent」的评测从玩具任务推到了可复现的真实任务，同时立下了一个到现在都没被彻底解决的门槛。 |
| 2023-06-09 | [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) | 开放式对话没法靠传统 benchmark 评，用强模型当裁判是关键解法，但没人系统查过它靠不靠谱。这篇把 LLM-as-a-judge 的位置偏见、冗长偏好、自我增强偏见和推理能力局限逐条量化，并给出缓解办法；同时用 MT-bench（多轮题集）与 Chatbot Arena（众包对战）验证强裁判与人类偏好的一致性。落地价值在于它是「用模型评模型」这件事的合法性依据与已知缺陷清单，写评测提示词前该先看它。 |

## 安全与可控 `safety`

权限边界、越权、注入、护栏。

| 日期 | 论文 | 结论（问题 / 方法 / 落地） |
|---|---|---|
| 2026-11-29 | [Explicit authorization scope improves LLM-based permission checking in coding agents](https://arxiv.org/abs/2611.39420) | coding agent 的 auto 模式把审批权交给权限检查器，而自然语言的用户请求往往没说清授权范围。作者在 DevOps 和 prompt injection 两个 benchmark 上记录 Claude Code、Codex、Qwen Code 的实际动作与审批决定，再对同一批动作做单独复评，把模型能力、可用信息、显式授权规则三者的作用拆开。结论刺眼：在原始用户请求下，三个权限检查器对越界动作的误批率达到 54%–93%，换更强的模型或给更多上下文都不能稳定降低；143 个越界动作里有 132 个违反的是「用户请求和工具输出里都没写」的授权规则。补上显式授权范围才是有效干预。 落地含义：靠更强的模型或更长的上下文解决不了越权——必须把授权范围写成结构化规则并显式校验。任何把审批交给模型的 auto 模式，都要先假设它会把边界放宽一半以上来设计兜底。 |

## 训练与推理 `training`

RL 后训练、推理时算力、小模型策略。

| 日期 | 论文 | 结论（问题 / 方法 / 落地） |
|---|---|---|
| 2026-11-30 | [SuffiCE: Densifying Supervision for Context Compaction in Agentic Reinforcement Learning](https://arxiv.org/abs/2611.41420) | 把上下文压缩塞进 agentic RL 能让 agent 突破窗口限制，但现有做法只用稀疏的结果奖励，而任务失败时你分不清是摘要漏了信息还是决策本来就错——这个信用分配断点导致模型学不会写摘要，形成冷启动死结。SuffiCE 绕开「直接给摘要打分」：延迟摘要，先在原始上下文下跑出参考动作，再看这些动作在压缩后上下文下的似然，用两者的兼容性当稠密信号。给出的是训练侧方案，但对推理侧的启示很直接——压缩前后各问一次「下一步做什么」，答案分歧大就说明这次压缩丢了东西。 |
| 2025-12-01 | [The Art of Scaling Test-Time Compute for Large Language Models](https://arxiv.org/abs/2512.02008) | 「加推理算力会变好」已是共识，但落到工程上大家还是靠拍脑袋决定 k 和 N 怎么配、用哪种采样策略。作者把 first-finish、last-finish、beam search 放在同一刻度上比：8 个开源模型（7B–235B）、4 个推理数据集、累计 300 亿 token，用总 token 与顺序 token 两种口径统一算力。三条结论：没有通用最优策略；推理模型的轨迹形态可分为 short-horizon 与 long-horizon 两类，且由后训练方法决定（GRPO 系偏短，Qwen3 用 GSPO 偏长）；给定模型类型下，最优 TTS 性能随算力预算单调上升。最优策略随预算三段迁移：低预算取最短、中预算束搜索、高预算多数投票，而 beam search 在 short-horizon 与非推理模型上是逆缩放。 所以采样预算要按场景分档配，而不是全局一个数：低预算只跑最短链，高预算才开大 N 的多数投票。beam search 不该默认开——在这批模型上它是下坡路；而判断「该不该让模型写长」看的是后训练配方，不是参数量。 |
| 2025-06-02 | [Small Language Models are the Future of Agentic AI](https://arxiv.org/abs/2506.02153) | 这是篇 position paper，论点很具体：agentic 系统里大量调用是少数几类专门任务的高频重复，几乎不需要通用对话能力，而大模型在这些场合既贵又过度。作者从 SLM 当前能力、agent 系统的常见架构、部署经济学三个角度论证小模型更合适。落地价值不在技术细节而在预算分配：先把 agent 的调用按「重复度高、任务窄」筛出来下沉到小模型，剩下的才配大模型——这是成本工程最直接的一刀。 |
| 2025-04-15 | [ReTool: Reinforcement Learning for Strategic Tool Use in LLMs](https://arxiv.org/abs/2504.11536) | 用 RL 训出来的推理模型在纯文本推理上很强，但遇到几何、精确计算、复杂方程时明显不如代码解释器。ReTool 把工具集成进长链条推理：在自然语言推理过程中动态插入实时代码执行，并用一套自动化 RL 范式在多轮实时执行的 rollout 上教学「什么时候调、怎么调」。落地价值是它给出了「推理模型 + 工具」的训练侧答案，而工程侧的对应问题——何时把工具交给推理链——也因此有了依据。 |
| 2025-01-22 | [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948) | 推理能力此前高度依赖大量人工标注的推理轨迹。DeepSeek-R1 证明纯强化学习即可激励出推理能力，无需人类标注推理路径，并且在训练中自发涌现出自我反思、验证、动态调整策略等高级模式。落地意义有两层：一是推理模型不再需要昂贵的标注流水线；二是「模型自己涌现出的反思行为」为 agent 的自检循环提供了模型侧依据。 |

---

## 怎么维护

```bash
# 1. 抓候选（arXiv RSS，不需要 API key）
python scripts/paper_radar.py fetch --feeds cs.AI,cs.CL,cs.MA,cs.SE
# 2. 挑论文、写结论（口径见 Skill：.agents/skills/paper-radar/SKILL.md）
# 3. 写进目录并重排
python scripts/paper_radar.py add --file doc/papers/_inbox/rows-YYYY-MM-DD.json
python scripts/paper_radar.py check
```

工作流说明见 [论文雷达工作流](../workflows/论文雷达.md)。

