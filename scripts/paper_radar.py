#!/usr/bin/env python3
"""paper_radar —— 论文推荐目录的确定性部分。

目录只有一份文件：``doc/papers/README.md``，它是真相源，也是产物。
本脚本只做模型做不稳的三件事：抓候选、排序、校验格式。

    python scripts/paper_radar.py fetch   --feeds cs.AI,cs.CL,cs.MA,cs.SE
    python scripts/paper_radar.py add     --file rows.json
    python scripts/paper_radar.py sort
    python scripts/paper_radar.py check
    python scripts/paper_radar.py list    --type harness

``add`` / ``sort`` 会重排表格并重写文件；``check`` 只读。
判断（收哪篇、结论怎么写）不在脚本里——那是 SKILL.md 的事。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from collections import OrderedDict
from datetime import date, datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPERS_DIR = REPO_ROOT / "doc" / "papers"
INDEX_PATH = PAPERS_DIR / "README.md"
INBOX_DIR = PAPERS_DIR / "_inbox"

RSS_URL = "https://rss.arxiv.org/rss/{feed}"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# 类型枚举。顺序即目录中的分组顺序：从底层范式到工程落地，再到训练侧。
# 改这张表等于改收录口径，必须在 doc/workflows/论文雷达.md 里留痕。
TYPES: "OrderedDict[str, tuple[str, str]]" = OrderedDict([
    ("basics", ("基础范式", "推理-行动循环、反思、搜索、自主探索——解释 Agent 为什么长成今天这样")),
    ("harness", ("脚手架与循环", "Harness/Loop 工程：状态管理、预算路由、终止判据、模型与脚手架的贡献划分")),
    ("context", ("上下文工程", "压缩、长上下文、把跨轮状态从对话历史里搬出来")),
    ("tool", ("工具与协议", "function calling、MCP、代码即动作、工具修复与治理")),
    ("multi-agent", ("多 Agent", "编排、协作基准、失败模式")),
    ("memory", ("记忆与 RAG", "长期记忆、检索增强、知识图谱")),
    ("eval", ("评估与基准", "benchmark、LLM 当评委、任务成功率之外的指标")),
    ("safety", ("安全与可控", "权限边界、越权、注入、护栏")),
    ("training", ("训练与推理", "RL 后训练、推理时算力、小模型策略")),
])

MIN_CONCLUSION = 40   # 低于这个字数说明写成了口号，不是"解决了什么问题 + 用了什么方法"
MAX_CONCLUSION = 600  # 超过这个字数说明写成摘要翻译了，该砍
HEADLINE_COUNT = 8    # "最近收录"跨类型展示几条

ROW_RE = re.compile(
    r"^\|\s*(\d{4}-\d{2}-\d{2})\s*\|\s*\[(.+?)\]\((https?://[^)\s]+)\)\s*\|\s*(.*?)\s*\|\s*$"
)
SECTION_RE = re.compile(r"^##\s+.+?`([a-z-]+)`\s*$")
UPDATED_RE = re.compile(r"最后更新：(\d{4}-\d{2}-\d{2})")
ARXIV_RE = re.compile(r"^https://arxiv\.org/abs/(\d{4}\.\d{4,5})(v\d+)?$")


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def today() -> str:
    return date.today().isoformat()


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def fail(msg: str) -> None:
    print(f"✗ {msg}", file=sys.stderr)
    sys.exit(1)


def cell(text: str) -> str:
    """表格单元格：竖线会截断列，换行会拆行，统一转全角/空格。"""
    return (text or "").replace("|", "｜").replace("\n", " ").strip()


def arxiv_id(url: str) -> str:
    match = ARXIV_RE.match(url)
    return match.group(1) if match else ""


# ---------------------------------------------------------------------------
# 解析 / 渲染
# ---------------------------------------------------------------------------
def parse_index(text: str) -> tuple[list[dict], str]:
    """从 Markdown 反解条目，返回 (entries, updated_at)。

    entries 里不带 type 以外的派生字段；顺序按文件出现顺序保留，
    排序交给 sort_entries()，避免解析阶段悄悄改顺序。
    """
    entries: list[dict] = []
    current = ""
    updated = ""
    for line in text.splitlines():
        if not updated:
            hit = UPDATED_RE.search(line)
            if hit:
                updated = hit.group(1)
        section = SECTION_RE.match(line)
        if section and section.group(1) in TYPES:
            current = section.group(1)
            continue
        row = ROW_RE.match(line)
        if row and current:
            day, title, url, conclusion = row.groups()
            entries.append({
                "date": day,
                "title": title.strip(),
                "url": url.strip(),
                "type": current,
                "conclusion": conclusion.strip(),
            })
    return entries, updated


def sort_entries(entries: list[dict]) -> list[dict]:
    """类型按 TYPES 的顺序分组，组内时间倒序，同一天按 arXiv id 倒序。

    渲染与"是否已排序"的判定共用这一个函数——两处各写一套排序，
    迟早会出现"sort 跑完 check 仍说没排序"这种自相矛盾的输出。
    """
    grouped: dict[str, list[dict]] = {name: [] for name in TYPES}
    for entry in entries:
        grouped.setdefault(entry["type"], []).append(entry)
    ordered: list[dict] = []
    for name in TYPES:
        ordered.extend(sorted(grouped.get(name, []),
                              key=lambda e: (e["date"], arxiv_id(e["url"])), reverse=True))
    return ordered


def render_index(entries: list[dict], updated: str) -> str:
    grouped: dict[str, list[dict]] = {name: [] for name in TYPES}
    for entry in sort_entries(entries):
        grouped.setdefault(entry["type"], []).append(entry)

    newest = sorted(entries, key=lambda e: (e["date"], arxiv_id(e["url"])), reverse=True)
    lines: list[str] = []
    lines.append("# 论文推荐目录 · Paper Radar")
    lines.append("")
    lines.append("> 只收与 **Agent 落地应用** 有关的论文：每条写清「解决了什么问题 / 用了什么方法 / 对工程有什么影响」。")
    lines.append("> 这份文件既是索引也是真相源；用 `python scripts/paper_radar.py add` 追加，脚本会按类型分组、组内时间倒序。")
    lines.append(f">")
    lines.append(f"> 最后更新：{updated} ｜ 共 {len(entries)} 篇 ｜ 按类型分组，组内时间倒序")
    lines.append("")

    lines.append("## 类型导航")
    lines.append("")
    lines.append("| 类型 | 篇数 | 覆盖范围 |")
    lines.append("|---|---|---|")
    for name, (label, scope) in TYPES.items():
        count = len(grouped.get(name, []))
        if count == 0:
            continue
        lines.append(f"| [{label}](#{name}) `{name}` | {count} | {scope} |")
    lines.append("")

    lines.append("## 最近收录")
    lines.append("")
    for entry in newest[:HEADLINE_COUNT]:
        label = TYPES[entry["type"]][0] if entry["type"] in TYPES else entry["type"]
        lines.append(f"- `{entry['date']}` [{entry['title']}]({entry['url']}) · {label}")
    lines.append("")
    lines.append("---")
    lines.append("")

    for name, (label, scope) in TYPES.items():
        group = grouped.get(name, [])
        if not group:
            continue
        lines.append(f"## {label} `{name}`")
        lines.append("")
        lines.append(f"{scope}。")
        lines.append("")
        lines.append("| 日期 | 论文 | 结论（问题 / 方法 / 落地） |")
        lines.append("|---|---|---|")
        for entry in group:
            lines.append(f"| {entry['date']} | [{cell(entry['title'])}]({entry['url']}) | {cell(entry['conclusion'])} |")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 怎么维护")
    lines.append("")
    lines.append("```bash")
    lines.append("# 1. 抓候选（arXiv RSS，不需要 API key）")
    lines.append("python scripts/paper_radar.py fetch --feeds cs.AI,cs.CL,cs.MA,cs.SE")
    lines.append("# 2. 挑论文、写结论（口径见 Skill：.agents/skills/paper-radar/SKILL.md）")
    lines.append("# 3. 写进目录并重排")
    lines.append("python scripts/paper_radar.py add --file doc/papers/_inbox/rows-YYYY-MM-DD.json")
    lines.append("python scripts/paper_radar.py check")
    lines.append("```")
    lines.append("")
    lines.append("工作流说明见 [论文雷达工作流](../workflows/论文雷达.md)。")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------
def validate(entries: list[dict]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    seen: dict[str, str] = {}

    for index, entry in enumerate(entries):
        where = f"第 {index + 1} 条《{entry.get('title', '?')[:28]}》"
        day = entry.get("date", "")
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", day):
            errors.append(f"{where} 日期不是 YYYY-MM-DD：{day!r}")
        else:
            try:
                date.fromisoformat(day)
            except ValueError:
                errors.append(f"{where} 日期不存在：{day}")

        if entry.get("type") not in TYPES:
            errors.append(f"{where} 类型不在枚举内：{entry.get('type')!r}（可选 {list(TYPES)}）")

        url = entry.get("url", "")
        pid = arxiv_id(url)
        if not pid:
            errors.append(f"{where} 链接不是规范的 arXiv abs 地址：{url}")
        elif pid in seen:
            errors.append(f"{where} 与《{seen[pid]}》重复收录同一个 arXiv id：{pid}")
        else:
            seen[pid] = entry.get("title", "")

        if not entry.get("title"):
            errors.append(f"{where} 缺标题")

        conclusion = entry.get("conclusion", "")
        if len(conclusion) < MIN_CONCLUSION:
            errors.append(
                f"{where} 结论只有 {len(conclusion)} 字（<{MIN_CONCLUSION}）：要写成"
                f"「解决了什么问题 + 用了什么方法 + 对落地有什么影响」，不是一句口号"
            )
        if len(conclusion) > MAX_CONCLUSION:
            warnings.append(f"{where} 结论 {len(conclusion)} 字，偏长（>{MAX_CONCLUSION}），检查是不是摘要翻译")

    return errors, warnings


# ---------------------------------------------------------------------------
# 命令
# ---------------------------------------------------------------------------
def load_index() -> tuple[list[dict], str]:
    if not INDEX_PATH.exists():
        return [], today()
    return parse_index(INDEX_PATH.read_text(encoding="utf-8"))


def cmd_check(args: argparse.Namespace) -> None:
    entries, updated = load_index()
    errors, warnings = validate(entries)
    counts = {name: sum(1 for e in entries if e["type"] == name) for name in TYPES}
    print(f"catalog: {display_path(INDEX_PATH)}（最后更新 {updated}）")
    print("条目 %d 篇：%s" % (len(entries), "，".join(f"{TYPES[k][0]} {v}" for k, v in counts.items() if v)))
    ordered = sort_entries(entries) == entries
    if not ordered:
        warnings.append("类型分组或时间顺序不合规，跑 `sort` 重排")
    for warning in warnings:
        print(f"⚠ {warning}")
    for error in errors:
        print(f"✗ {error}")
    if errors:
        print(f"\n{len(errors)} ERROR / {len(warnings)} WARN —— 不通过")
        sys.exit(1)
    print(f"\n0 ERROR / {len(warnings)} WARN —— 通过")


def cmd_sort(args: argparse.Namespace) -> None:
    entries, updated = load_index()
    errors, _ = validate(entries)
    if errors:
        for error in errors:
            print(f"  ✗ {error}", file=sys.stderr)
        fail("校验不通过，先修内容再排序")
    INDEX_PATH.write_text(render_index(sort_entries(entries), updated) + "\n", encoding="utf-8")
    print(f"✓ 重排 {len(entries)} 篇 → {display_path(INDEX_PATH)}")


def cmd_add(args: argparse.Namespace) -> None:
    rows_path = Path(args.file)
    if not rows_path.exists():
        fail(f"找不到 {rows_path}")
    rows = json.loads(rows_path.read_text(encoding="utf-8"))
    if isinstance(rows, dict):
        rows = rows.get("entries", [rows])

    entries, _ = load_index()
    known = {arxiv_id(e["url"]) for e in entries}
    added, skipped = 0, []
    for row in rows:
        url = row.get("url") or f"https://arxiv.org/abs/{row.get('id', '')}"
        pid = arxiv_id(url)
        if pid in known:
            skipped.append(pid)
            continue
        entries.append({
            "date": row["date"],
            "title": row["title"],
            "url": url,
            "type": row["type"],
            "conclusion": row["conclusion"],
        })
        known.add(pid)
        added += 1

    errors, warnings = validate(entries)
    if errors:
        print("校验不通过，未写入：", file=sys.stderr)
        for error in errors:
            print(f"  ✗ {error}", file=sys.stderr)
        sys.exit(1)

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.write_text(render_index(sort_entries(entries), today()) + "\n", encoding="utf-8")
    print(f"✓ 新增 {added} 条" + (f"，跳过重复 {len(skipped)} 条（{', '.join(skipped)}）" if skipped else ""))
    for warning in warnings:
        print(f"⚠ {warning}")
    print(f"→ {display_path(INDEX_PATH)} 已按类型分组、组内时间倒序")


def cmd_list(args: argparse.Namespace) -> None:
    entries, _ = load_index()
    if args.type:
        entries = [e for e in entries if e["type"] == args.type]
    for entry in sort_entries(entries):
        print(f"[{entry['type']:<11}] {entry['date']}  {arxiv_id(entry['url'])}  {entry['title'][:66]}")
    print(f"\n共 {len(entries)} 篇")


# ---------------------------------------------------------------------------
# fetch：抓候选（这部分与目录结构无关，只产出待 triage 的清单）
# ---------------------------------------------------------------------------
DEFAULT_PROXY = os.environ.get("PAPER_RADAR_PROXY", "")

KEYWORDS: list[tuple[str, str]] = [
    ("harness", "harness"), ("scaffold", "harness"), ("agent loop", "harness"),
    ("agentic loop", "harness"), ("test-time", "harness"),
    ("context engineering", "context"), ("context window", "context"),
    ("compaction", "context"), ("long-context", "context"), ("context management", "context"),
    ("tool use", "tool"), ("tool calling", "tool"), ("function calling", "tool"),
    ("model context protocol", "tool"), ("mcp", "tool"), ("tool schema", "tool"),
    ("multi-agent", "multi-agent"), ("multiagent", "multi-agent"),
    ("orchestrat", "multi-agent"), ("subagent", "multi-agent"),
    ("agent memory", "memory"), ("long-term memory", "memory"),
    ("retrieval-augmented", "memory"), ("graphrag", "memory"),
    ("benchmark", "eval"), ("llm-as-judge", "eval"), ("llm as a judge", "eval"),
    ("evaluation", "eval"), ("swe-bench", "eval"), ("tau-bench", "eval"), ("gaia", "eval"),
    ("prompt injection", "safety"), ("jailbreak", "safety"), ("guardrail", "safety"),
    ("sandbox", "safety"), ("permission", "safety"), ("authorization", "safety"),
    ("reinforcement learning", "training"), ("post-training", "training"),
    ("distillation", "training"), ("reasoning model", "training"),
    ("coding agent", "harness"), ("computer use", "harness"), ("web agent", "harness"),
]


def http_get(url: str, proxy: str = "", retries: int = 3, timeout: int = 30) -> bytes:
    handlers = []
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    opener = urllib.request.build_opener(*handlers)
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with opener.open(request, timeout=timeout) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            last = error
            if attempt < retries:
                time.sleep(2 * attempt)
    raise RuntimeError(f"{url} 抓取失败（重试 {retries} 次）：{last}")


def parse_rss(xml_bytes: bytes) -> list[dict]:
    root = ET.fromstring(xml_bytes)
    items = []
    for node in root.iter("item"):
        title = (node.findtext("title") or "").strip()
        link = (node.findtext("link") or "").strip()
        description = (node.findtext("description") or "").strip()
        creator = (node.findtext("{http://purl.org/dc/elements/1.1/}creator") or "").strip()
        announce = (node.findtext("{http://arxiv.org/schemas/atom}announce_type") or "").strip()
        pub_date = (node.findtext("pubDate") or "").strip()
        guid = (node.findtext("guid") or "").strip()
        categories = [(c.text or "").strip() for c in node.findall("category") if (c.text or "").strip()]

        pid = arxiv_id(link) or (re.search(r"oai:arXiv\.org:(\d{4}\.\d{4,5})", guid).group(1)
                                 if re.search(r"oai:arXiv\.org:(\d{4}\.\d{4,5})", guid) else "")
        if not pid:
            continue

        abstract_match = re.search(r"Abstract:\s*(.*)", description, re.S)
        abstract = re.sub(r"\s+", " ", abstract_match.group(1)).strip() if abstract_match else ""
        published = ""
        if pub_date:
            try:
                published = datetime.strptime(pub_date[:16], "%a, %d %b %Y").date().isoformat()
            except ValueError:
                published = ""

        items.append({
            "id": pid,
            "title": re.sub(r"\s+", " ", title),
            "url": f"https://arxiv.org/abs/{pid}",
            "abstract": abstract,
            "authors": [a.strip() for a in creator.split(",") if a.strip()],
            "categories": categories,
            "announce_type": announce,
            "published": published,
            "feed": "",
        })
    return items


def score_item(item: dict) -> tuple[int, list[str], list[str]]:
    title = item["title"].lower()
    abstract = item["abstract"].lower()
    hits: list[str] = []
    topics: set[str] = set()
    total = 0
    for word, topic in KEYWORDS:
        if word in title:
            total += 3
            hits.append(f"{word}@title")
            topics.add(topic)
        elif word in abstract:
            total += 1
            hits.append(f"{word}@abstract")
            topics.add(topic)
    return total, hits, sorted(topics)


def cmd_fetch(args: argparse.Namespace) -> None:
    entries, _ = load_index()
    known = {arxiv_id(e["url"]) for e in entries}

    feeds = [f.strip() for f in args.feeds.split(",") if f.strip()]
    collected: dict[str, dict] = {}
    for feed in feeds:
        try:
            raw = http_get(RSS_URL.format(feed=feed), proxy=args.proxy)
        except RuntimeError as error:
            print(f"⚠ {feed} 跳过：{error}", file=sys.stderr)
            continue
        items = parse_rss(raw)
        fresh = 0
        for item in items:
            if args.new_only and item["announce_type"] not in ("new", ""):
                continue
            if item["id"] in known:
                continue
            item["feed"] = feed
            score, hits, topics = score_item(item)
            item["score"] = score
            item["hits"] = hits
            item["topics"] = topics
            if item["id"] in collected:
                existing = collected[item["id"]]
                existing["topics"] = sorted(set(existing["topics"]) | set(topics))
                continue
            collected[item["id"]] = item
            fresh += 1
        print(f"  {feed}: {len(items)} 条 RSS，{fresh} 条新候选（目录里没有的）")

    candidates = [c for c in collected.values() if c["score"] >= args.min_score]
    candidates.sort(key=lambda c: (-c["score"], c["id"]))

    INBOX_DIR.mkdir(parents=True, exist_ok=True)
    out_path = INBOX_DIR / f"{today()}-candidates.json"
    out_path.write_text(
        json.dumps({
            "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "feeds": feeds,
            "min_score": args.min_score,
            "known_entries": len(known),
            "candidates": candidates,
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\n候选 {len(candidates)} 篇（已收录 {len(known)} 篇不重复列出）→ {display_path(out_path)}")
    for item in candidates[: args.limit]:
        topics = ",".join(item["topics"]) or "-"
        print(f"  [{item['score']:>3}] {item['id']}  {topics:<22} {item['title'][:70]}")
    if len(candidates) > args.limit:
        print(f"  …… 另有 {len(candidates) - args.limit} 篇，见 JSON")
    print("\n下一步：读这份 JSON 挑 ≤5 篇，按 SKILL.md 写结论，再用 add 入库。")


def main() -> None:
    parser = argparse.ArgumentParser(description="paper_radar —— 论文推荐目录的确定性部分")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="从 arXiv RSS 抓候选论文")
    p_fetch.add_argument("--feeds", default="cs.AI,cs.CL,cs.MA,cs.SE,cs.LG")
    p_fetch.add_argument("--min-score", type=int, default=3)
    p_fetch.add_argument("--limit", type=int, default=25)
    p_fetch.add_argument("--proxy", default=DEFAULT_PROXY)
    p_fetch.add_argument("--new-only", action="store_true", default=True,
                         help="只要 announce_type=new（交叉投放与修订版不算新论文）")
    p_fetch.add_argument("--include-all-types", dest="new_only", action="store_false")
    p_fetch.set_defaults(func=cmd_fetch)

    p_add = sub.add_parser("add", help="追加条目并重排目录")
    p_add.add_argument("--file", required=True)
    p_add.set_defaults(func=cmd_add)

    p_sort = sub.add_parser("sort", help="按类型分组、组内时间倒序重排")
    p_sort.set_defaults(func=cmd_sort)

    p_check = sub.add_parser("check", help="校验格式与收录口径")
    p_check.set_defaults(func=cmd_check)

    p_list = sub.add_parser("list", help="列出已收录论文")
    p_list.add_argument("--type", choices=list(TYPES))
    p_list.set_defaults(func=cmd_list)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    main()
