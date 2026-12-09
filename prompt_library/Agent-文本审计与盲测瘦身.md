---
name: agent-text-audit-ablation
scene: 仓库里堆了一堆给 Agent 看的规则/技能/规范文档，想验证哪些真的值得占上下文窗口，哪些该删
tags: [明星提示词, 上下文工程, 规则瘦身, 盲测, Agent]
author: lauren (@poteto)
origin: https://x.com/poteto/status/2128595523787431957
origin_date: 2026-12-04
updated: 2026-12-08
---

# Agent · 文本审计与盲测瘦身

> 核心取舍：**用盲测判决文字，而不是用感觉**。所有"这条规则很重要"的说法都不可信，
> 除非你做过对照实验证明删掉它之后表现变差。这条提示词把"删文档"从一场争论变成可执行的三组对照。

## 为什么它是「明星提示词」

| 项 | 内容 |
|---|---|
| 作者 | lauren（[@poteto](https://x.com/poteto)），前 Meta/TC39，现在做 Agent Engineering |
| 原帖 | 2026-12-04 发在 X，长文形式：https://x.com/poteto/status/2128595523787431957 |
| 扩散 | 发帖后被大量转发，出现[中文转述](https://news.sulat.com/2026/12/06/agents-md-prompt/)与[逐字存档仓库](https://github.com/InDreamer/agent-text-audit-prompt) |
| 火的原因 | 它给出了一个**可判决**的方法：不是"建议你精简规则"，而是"三组对照 × 三次复现 × 预登记淘汰线" |
| 实测证据 | 有第三方环境跑完整轮并公开指标（见下方「第三方实测」） |

**判定它算明星提示词的标准**（这个库的判断口径，不是热度）：出处可考证到具体人和具体时间 + 被独立转述/存档 + **有人拿真实仓库跑出过数据**。三条都满足才算，否则只是转发量高。

## 提示词

```text
审计本仓库中所有**面向智能体的非结构化文本**（AGENTS.md、技能文件、Cursor 规则、
架构/规范类 Markdown 文档），并尽可能用**可执行代码、类型、lint 规则和测试**替换它们。
然后用实证方法证明：哪些文字真正挣到了它占用的上下文窗口。

1. 盘点
   列出每一份文档、规则、技能文件及其字节大小，并把其中每一条陈述归类：
   - **复述代码或类型** → 删除
   - **可被机制强制** → 转成 linter、编译器检查、带类型的 API 或测试，然后删掉这段散文
   - **无法进一步简化的判断性内容** → 保留候选，但仅当它足够简洁时才考虑

2. 精简并强制执行
   先把可被强制的规则搬进 CI / lint / 测试，再删掉已死的文字，
   并把根目录指令压缩到「只剩自动化检查抓不到的东西」。

3. 盲测消融评估（在保留任何剩余指令/技能之前必须做）
   - 从本仓库挑 1–2 个有代表性的真实任务，配一套客观评分标准和压力测试。
   - **运行前预登记一条淘汰规则**（例：除非较大文本集的中位数得分比更小的文本集高出
     至少 2 分，否则丢弃较大的文本集）。
   - 在**只差"被测文本"**的干净提交上，为每个条件跑 3 次全新的隔离复现：
     - A：完整的现有指令 / 技能
     - B：只含领域相关的指令
     - C：仅最小根指令（0 个技能、0 份额外文档）
   - 审计 transcript 里的泄漏：核实哪些文件**真的被打开过**，哪些只是躺在 system prompt 里。
   - 只对盲化后的 diff 与构建产物评分（剥掉分支名、SHA、备注），
     用一个独立的评委模型 + 自动化探针测试来打分。

4. 出报告并执行判决
   给出计分卡：哪些文档/技能**从未被打开过**、额外文字在哪些地方有害、哪些地方有用；
   然后**删掉所有没通过预登记淘汰规则的东西**。
   把重复出现的失效模式转化为测试或 lint，而不是写成新的散文。
```

## 变量说明

| 变量 | 填什么 | 不填会怎样 |
|---|---|---|
| 无显式变量 | 直接在目标仓库里跑，它自己会找目标文件 | 在空的/没有 Agent 文本的仓库里跑，会得出"没什么可删"的结论 |
| 淘汰规则 | 第 3 步的预登记阈值（默认"中位数高出 ≥2 分"） | 不预登记就必定事后合理化：跑完总能找到理由保留 |

## 设计要点

1. **先分类再删除，而不是先读再评价** —— 三类（复述代码 / 可机制强制 / 不可简化的判断）覆盖了所有 Agent 文本。
   大多数人删文档是靠"感觉这条没用"，而分类让决定变得可辩论：这条属于哪类？
2. **"可被机制强制"是最容易被忽略的一类** —— 写了"提交前必须跑测试"这条规则，不如直接加个 pre-commit hook。
   这条提示词强制你去检查：你的规则里有多少其实是**本该写成代码的东西**。
3. **预登记淘汰规则是关键设计** —— 这是科学方法里防自欺的标准手段。不预登记，
   "多出来的文字看起来有用"几乎总会成立，因为你会拿它最好的表现对比别人最差的表现。
4. **三组对照（A 完整 / B 领域 / C 最小）** —— 只测"删 vs 不删"区分不出"是哪些文字在起作用"；
   三组能定位到具体层级。
5. **"只差被测文本"的干净提交** —— 这条防的是最常见的技术债：分支不同、依赖不同、代码不同，
   然后你把差异归因到文档上。
6. **审计"文件是否真的被打开过"** —— 这是最狠的一步。大量技能文档**从来没被读过**，
   但每轮都在消耗 token。这种情况下它不是"效果差"，是"零效果"。
7. **独立评委 + 盲化** —— 让写文档的人评自己的文档必然偏。剥离分支名和 SHA 才能真盲。
8. **"把失效模式转成测试而不是新散文"** —— 一句话堵死了"每出一次问题就加一条规则"的膨胀循环。

## 已知局限

- **成本高**。3 组 × 3 次 = 9 次完整任务跑，还得配评分标准与评委。小仓库不值得做全套，
  可以只跑 A/C 两组 × 2 次。
- **依赖"有客观评分标准的任务"**。如果你的仓库主要是文档而不是代码，
  挑不出可自动评分的任务，这一整套方法会退化成主观判断。
- **对"零打开"的文件特别好用，对"偶尔有用"的文件很难判**。一个技能可能每 20 次才用一次，
  但每次用上都救了大忙——中位数计分会把它误杀。这类要单独人工复核。
- **需要能跑 Agent 且能控制上下文注入的工具**。纯粹的网页版聊天里没有"技能按需加载"，
  第 3 步没法做。
- **原帖是英文，中文版是意译**。英文原文见下方附录，两版的语义我逐句核对过，但
  "irreducible judgment call" 这类术语翻译会有损耗——拿不准时以原文为准。

## 第三方实测

以下数据来自用户提供的一份《Antigravity 环境形式化审计与盲测优化成果总览》报告截图。
**不是本仓库复现的**，我无法验证其方法细节，仅作为"这条提示词在真实环境里能跑出什么结果"的参考：

| 优化维度 | 改造前 | 改造后 | 变化 |
|---|---|---|---|
| 每轮起手上下文基线（Turn-1） | ~22,500 tokens | ~15,900 tokens | **-6,600 tokens（-29%）** |
| 规则 + 工作流纯文本体积 | 14,054 B（7 份） | 4,861 B（4 份） | **-65.4%** |
| 每轮常驻外部 Skill 描述 | 42 个 / 9,439 B | 32 个 / 5,976 B | **-36.7%** |
| 清理磁盘空间 | 7 个零打开 Skill + 5 组孤儿 MCP 缓存 + 2 份死工作流 | 全部清理并归档备份 | 释放 1.31 MB |
| 剥离自动检索池 | — | 移出自动索引（不删源码） | 移出 3.26 MB |

方法论标注为 **3 类真实任务 × 3 组对照 × 3 次隔离复现 = 27 次独立双盲实测**，
结论是"零质量倒退"。这里唯一想指出的是：**-29% 的上下文节省是确定的，"
零质量倒退"是 27 次抽样下的统计结论，不是保证**——3 个任务代表不了一个仓库的全部工作。

## 实测记录

- 状态：未在本仓库实测（原帖性质是方法，第三方有公开报告）
- 模型：
- 任务：
- 结果：

> 本仓库其实是个合适的试验对象：`doc/` 下 64 个 md 共 1.42 MB，
> `.agents/skills/` 三个 SKILL.md 共 27.7 KB 会被按需加载。但没有 AGENTS.md / .cursorrules，
> 所以第 1 步的"根指令"部分无对象可审——要跑的话得先确定哪些文本算"面向智能体"。

## 原文附录（英文，逐字）

来源：[InDreamer/agent-text-audit-prompt](https://github.com/InDreamer/agent-text-audit-prompt) 的逐字存档，与 X 原帖一致。

```text
here's a prompt you can try

Audit all unstructured agent-facing text in this repo (AGENTS.md, skills, cursor rules,
architecture/spec markdown docs) and replace as much of it as possible with executable code,
types, lints, and tests. Then prove empirically what text actually earns its context window.

1. Inventory: list every doc, rule, and skill file, its byte size, and classify each claim into:
   - Restates code or types (delete)
   - Mechanically enforceable (convert into a linter, compiler check, typed API, or test, then delete the prose)
   - Irreducible judgment call (candidate to keep, only if concise)

2. Prune and enforce: move enforceable rules into CI/lints/tests first, delete the dead prose,
   and shrink root instructions to only what automated checks cannot catch.

3. Run a blinded ablation eval before keeping any remaining instructions/skills:
   - Pick 1 to 2 representative real tasks from this repo with an objective rubric and stress tests.
   - Pre-register a prune rule before running (for example: drop the larger text set unless its
     median beats the smaller set by at least 2 points).
   - Run 3 fresh isolated replicates per condition on clean commits that differ ONLY in the text under test:
     - A: full current instructions/skills
     - B: domain-only instructions
     - C: minimal root instructions only (0 skills/extra docs)
   - Audit transcripts for leaks (verify which files were actually opened vs just sitting in the system prompt).
   - Grade blinded diffs + built artifacts only (strip branch names, SHAs, and notes)
     using a separate judge model + automated probe tests.

4. Report the scorecard, which docs/skills were never opened, where extra text hurt or helped,
   and delete everything that fails the pre-registered prune rule.
   Turn any recurring failure modes into tests or lints, not new prose.
```
