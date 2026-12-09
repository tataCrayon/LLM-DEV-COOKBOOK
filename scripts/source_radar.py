#!/usr/bin/env python3
"""source_radar —— 资讯来源清单的确定性部分。

真相源只有一份：``doc/资讯来源汇总.md``（人读的订阅清单）。
本脚本做模型做不稳的四件事：体检链接、分层归类、排本周阅读计划、核验后入库。

    python scripts/source_radar.py check              # 逐条实测链接，输出体检报告
    python scripts/source_radar.py check --offline    # 只解析不联网（改文件后自查用）
    python scripts/source_radar.py list --layer weekly
    python scripts/source_radar.py plan --minutes 30  # 按时间预算排本周读什么
    python scripts/source_radar.py add --url ... --name ... --section 一手 --why ...
    python scripts/source_radar.py retire --name "Papers With Code"

``add`` / ``retire`` 会改写文档；``check`` / ``list`` / ``plan`` 只读。
判断部分（该不该订、这个源还值不值得留）不在脚本里——那是 SKILL.md 的事。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DOC_PATH = REPO_ROOT / "doc" / "资讯来源汇总.md"
REPORT_PATH = REPO_ROOT / ".cache" / "source-health.json"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# 直连失败时兜底走的代理。国内直连部分站点会稳定超时，不留这条路
# 就会把"能打开但需要代理"误报成"源失效"。
DEFAULT_PROXY = os.environ.get("SOURCE_RADAR_PROXY", "http://127.0.0.1:7897")

# 阅读分层的默认归属：daily 每周扫、weekly 每周深读一篇、annual 一年一次、
# on-demand 有事才查。没列出的域名一律落到 on-demand——这不是漏配，
# 而是"新加的源默认不占你固定时间"这条纪律的落地。
LAYERS: dict[str, str] = {
    # 日常扫：更新频率高、单条成本低
    "simonwillison.net": "daily",
    "news.ycombinator.com": "daily",
    "jiqizhixin.com": "daily",
    # 每周深读：一篇能撑 20–30 分钟
    "anthropic.com": "weekly",
    "latent.space": "weekly",
    "lilianweng.github.io": "weekly",
    "oneusefulthing.org": "weekly",
    "interconnects.ai": "weekly",
    # 年度：只做总结与汇报
    "hai.stanford.edu": "annual",
    "stateof.ai": "annual",
}

LAYER_LABELS = {
    "daily": "日常扫",
    "weekly": "每周深读",
    "on-demand": "按需查",
    "annual": "年度读",
}

# 分层的时间预算（分钟）。plan 用它来把 --minutes 切给各层。
LAYER_COST = {"daily": 3, "weekly": 25, "annual": 30, "on-demand": 0}

SECTION_RE = re.compile(r"^##\s+(?:[一二三四五六七八九十]+、)?(.+?)\s*$")
# 表格行不做列数假设：`[36氪](…) ／ [虎嗅](…)` 这类并列写法把「名称列」
# 撑成了两个链接，用严格的 `| x | y |` 正则匹配会整行漏掉，第二个源就永远
# 不会被体检到。所以只认「以 | 开头且含链接」，再逐个展开。
ROW_RE = re.compile(r"^\|(.+)\|\s*$")
LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def fail(msg: str) -> None:
    print(f"✗ {msg}", file=sys.stderr)
    sys.exit(1)


def domain_of(url: str) -> str:
    host = re.sub(r"^https?://", "", url).split("/")[0].lower()
    return re.sub(r"^www\.", "", host)


def layer_of(url: str) -> str:
    host = domain_of(url)
    if host in LAYERS:
        return LAYERS[host]
    # 子域兜底：blog.langchain.com 命中 langchain.com 之类
    for known, layer in LAYERS.items():
        if host.endswith("." + known) or host == known:
            return layer
    return "on-demand"


def norm_url(url: str) -> str:
    return re.sub(r"^www\.", "", re.sub(r"^https?://", "", url.rstrip("/").lower()))


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------
def parse_sources(text: str) -> list[dict]:
    """从文档反解来源行：[名称](url) | 说明，并按 ## 标题记录所属分类。

    一个表格行可能并列多个链接，逐个展开——否则第二个源永远不会被体检到。
    """
    sources: list[dict] = []
    section = ""
    for line in text.splitlines():
        heading = SECTION_RE.match(line)
        if heading:
            section = heading.group(1)
            continue
        row = ROW_RE.match(line)
        if row and section:
            # 「说明」列取行内最后一个 | 之后的部分——前面可能并列了多个链接
            why = row.group(1).rsplit("|", 1)[-1].strip()
            for name, url in LINK_RE.findall(line):
                sources.append({
                    "name": name.strip(),
                    "url": url.strip(),
                    "why": why,
                    "section": section,
                    "layer": layer_of(url.strip()),
                })
    return sources


def load_sources() -> list[dict]:
    if not DOC_PATH.exists():
        fail(f"找不到 {display_path(DOC_PATH)}")
    return parse_sources(DOC_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 体检
# ---------------------------------------------------------------------------
def _fetch_once(url: str, proxy: str, timeout: int) -> dict:
    handlers = [urllib.request.HTTPSHandler(context=ssl._create_unverified_context())]
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    opener = urllib.request.build_opener(*handlers)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with opener.open(request, timeout=timeout) as response:
        body = response.read(200000).decode(
            response.headers.get_content_charset() or "utf-8", "replace")
        title = re.search(r"<title[^>]*>(.*?)</title>", body, re.S | re.I)
        return {
            "status": response.status,
            "final": response.geturl(),
            "title": re.sub(r"\s+", " ", title.group(1)).strip()[:80] if title else "",
        }


def probe(url: str, proxy: str = "", retries: int = 2, timeout: int = 25) -> dict:
    """抓一次，返回状态码、最终地址、标题。

    三个刻意的设计：

    1. **404/410 直接当结果返回**，不重试——这类是内容真的没了，重试只是
       把失败时间乘以次数。
    2. **403/405/429 换条路再试**。这类通常不是"源失效"，是站点按出口 IP
       反爬：同一个地址直连 403、走代理 200（实测 arena.ai 直连 403 / 代理
       200，infoq.com 直连 405 / 代理 200）。不换路就会误报失效，而**误报
       比漏报更伤**——人会真的去删一个还能用的源。
    3. 网络异常（超时/DNS/连接重置）先在本机重试，仍失败就经代理再试一轮。

    所以 `probe` 的结论是"这个源在当前网络环境下能不能拿到"，不是"这个
    域名在 DNS 里还存不存在"。体检报告里会标明是走哪条路拿到的。
    """
    routes = [proxy] if proxy else ["", DEFAULT_PROXY]
    # 这些码大概率是反爬而不是内容消失，值得换个出口再试一次
    retry_on_status = {403, 405, 429, 451, 503}
    last: dict = {"status": 0, "final": url, "title": "URLError"}

    for route_index, route in enumerate(routes):
        has_alternate = route_index < len(routes) - 1
        for attempt in range(1, retries + 1):
            try:
                result = _fetch_once(url, route, timeout)
                result["via"] = "proxy" if route else "direct"
                return result
            except urllib.error.HTTPError as error:
                last = {"status": error.code, "final": url, "title": "",
                        "via": "proxy" if route else "direct"}
                if error.code in retry_on_status and has_alternate:
                    break  # 换条路，别在同一个出口上耗
                return last
            except Exception as error:  # noqa: BLE001 - 网络异常形态很多，统一记成失败
                last = {"status": 0, "final": url, "title": type(error).__name__,
                        "via": "proxy" if route else "direct"}
                if attempt < retries:
                    time.sleep(2 * attempt)
    return last


def cmd_check(args: argparse.Namespace) -> None:
    sources = load_sources()
    seen: dict[str, str] = {}
    duplicates: list[str] = []
    for source in sources:
        key = norm_url(source["url"])
        if key in seen:
            duplicates.append(f"{source['name']} 与 {seen[key]} 是同一个地址")
        else:
            seen[key] = source["name"]

    untagged = [s["name"] for s in sources if s["layer"] == "on-demand"]
    results: list[dict] = []

    if args.offline:
        print(f"offline：只解析，不联网。来源 {len(sources)} 条\n")
        for source in sources:
            print(f"  [{LAYER_LABELS[source['layer']]:<4}] {source['section'][:14]:<16} {source['name'][:26]:<28} {source['url']}")
        print(f"\n分层概览：{len(sources)} 条中 "
              + "，".join(f"{LAYER_LABELS[k]} {sum(1 for s in sources if s['layer'] == k)}"
                          for k in LAYER_LABELS))
        print("未联网核验——要确认链接还活着，去掉 --offline 再跑一次。")
        if duplicates:
            print("\n重复登记（同一地址出现两次，必须删一处）：")
            for item in duplicates:
                print(f"  ✗ {item}")
            sys.exit(1)
        return

    print(f"体检 {len(sources)} 条来源（{date.today().isoformat()}）\n")
    for source in sources:
        result = probe(source["url"], args.proxy)
        result.update(url=source["url"], name=source["name"],
                      section=source["section"], layer=source["layer"])
        results.append(result)
        mark = "✓" if result["status"] == 200 else "✗"
        moved = f" → {domain_of(result['final'])}" if (
            result["status"] == 200 and norm_url(result["final"]) != norm_url(source["url"])) else ""
        via = "" if result.get("via") == "direct" else f" [{result.get('via', '?')}]"
        print(f"  {mark} {result['status']:>3} {source['name'][:24]:<26}{moved}{via}")

    # 分三类，因为它们的处理方式完全不同：
    #   gone        站点明确返回错误码 —— 内容真的没了，要处理
    #   unreachable 连不上（超时/DNS/重置）—— 只是这台机器拿不到，不是源死了
    #   moved       拿到了，但落地域名变了 —— 换书签
    gone = [r for r in results if r["status"] not in (0, 200)]
    unreachable = [r for r in results if r["status"] == 0]
    moved = [r for r in results if r["status"] == 200
             and domain_of(r["final"]) != domain_of(r["url"])]

    if duplicates:
        print("\n重复登记（同一地址出现两次，必须删一处）：")
        for item in duplicates:
            print(f"  ✗ {item}")
    if gone:
        print("\n明确失效（站点返回错误码，删掉或换地址）：")
        for r in gone:
            print(f"  ✗ {r['status']}  {r['name']}  {r['url']}")
    if unreachable:
        print("\n连不上（只说明本机当前拿不到，不等于源已死——手动打开确认后再决定）：")
        for r in unreachable:
            print(f"  ? {r['title'] or '网络异常'}  {r['name']}  {r['url']}")
    if moved:
        print("\n换了域名（书签该更新；正文里的说明也该跟着改）：")
        for r in moved:
            print(f"  ⚠ {r['name']}: {domain_of(r['url'])} → {domain_of(r['final'])}")
    if untagged:
        print(f"\n按需查（未分层，默认不占固定时间）：{len(untagged)} 条")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps({
        "checked_at": date.today().isoformat(),
        "total": len(sources),
        "gone": gone,
        "unreachable": unreachable,
        "moved": moved,
        "duplicates": duplicates,
        "results": results,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n报告 → {display_path(REPORT_PATH)}")

    # 只有"站点明确报错"和"重复登记"才让整体失败。
    # 连不上不给红牌：一次网络抖动就判死刑，会逼人删掉还能用的源。
    if duplicates or gone:
        print(f"\n{len(gone)} 条明确失效 / {len(duplicates)} 条重复"
              + (f" / {len(unreachable)} 条待人工确认" if unreachable else "")
              + " —— 不通过")
        sys.exit(1)
    print(f"\n0 条明确失效 / 0 条重复"
          + (f" / {len(unreachable)} 条待人工确认" if unreachable else "")
          + " —— 通过")


# ---------------------------------------------------------------------------
# 查询
# ---------------------------------------------------------------------------
def cmd_list(args: argparse.Namespace) -> None:
    sources = load_sources()
    if args.layer:
        sources = [s for s in sources if s["layer"] == args.layer]
    if args.section:
        sources = [s for s in sources if args.section in s["section"]]
    for source in sources:
        print(f"[{LAYER_LABELS[source['layer']]:<4}] {source['name'][:28]:<30} {source['url']}")
    print(f"\n共 {len(sources)} 条")


def cmd_plan(args: argparse.Namespace) -> None:
    """把时间预算切成可执行的阅读动作，而不是再列一遍清单。"""
    sources = load_sources()
    budget = args.minutes
    plan: list[tuple[str, dict, int]] = []
    spent = 0

    for source in [s for s in sources if s["layer"] == "daily"]:
        cost = LAYER_COST["daily"]
        if spent + cost > budget:
            break
        plan.append(("日常扫", source, cost))
        spent += cost

    weekly = [s for s in sources if s["layer"] == "weekly"]
    if weekly and spent + LAYER_COST["weekly"] <= budget:
        # 按 ISO 周数轮转，保证每周换一个源，不靠随机也不靠心情
        pick = weekly[date.today().isocalendar()[1] % len(weekly)]
        plan.append(("本周深读", pick, LAYER_COST["weekly"]))
        spent += LAYER_COST["weekly"]

    annual = [s for s in sources if s["layer"] == "annual"]
    if annual and date.today().month <= 2 and spent + LAYER_COST["annual"] <= budget:
        plan.append(("年度复盘", annual[0], LAYER_COST["annual"]))
        spent += LAYER_COST["annual"]

    print(f"本周阅读计划（预算 {budget} 分钟，实际排 {spent} 分钟）\n")
    for layer, source, cost in plan:
        print(f"  {cost:>2} min  [{layer}] {source['name']}")
        print(f"                   {source['url']}")
        print(f"                   → {source['why'][:52]}")
    if not plan:
        print("  预算不够做任何固定动作。要么加时间，要么承认这周只做按需查。")
    if spent < budget:
        left = budget - spent
        print(f"\n剩余 {left} 分钟：去「按需查」那几类里挑一条实际要用的——"
              f"带目的去查比无目的扫有效。")

    print(f"\n本周深读候选池（轮转命中 1 个）：")
    for source in weekly:
        print(f"  · {source['name']}")


# ---------------------------------------------------------------------------
# 写入
# ---------------------------------------------------------------------------
def cmd_add(args: argparse.Namespace) -> None:
    text = DOC_PATH.read_text(encoding="utf-8")
    sources = parse_sources(text)
    key = norm_url(args.url)
    if any(norm_url(s["url"]) == key for s in sources):
        fail(f"已存在同一地址：{args.url}")

    result = probe(args.url, args.proxy)
    if result["status"] != 200:
        fail(f"核验不通过（状态 {result['status'] or '连接失败'}），不写入。先确认能打开：{args.url}")

    lines = text.splitlines()
    section_at = None
    for index, line in enumerate(lines):
        heading = SECTION_RE.match(line)
        if heading and args.section in heading.group(1):
            section_at = index
            break
    if section_at is None:
        fail(f"找不到分类「{args.section}」，先看文档有哪些 ## 标题")

    row_at = None
    for index in range(section_at + 1, len(lines)):
        if lines[index].startswith("## "):
            break
        if lines[index].startswith("|"):
            row_at = index
    if row_at is None:
        fail(f"分类「{args.section}」下没有表格，先建表再 add")

    cell_why = args.why.replace("|", "｜").replace("\n", " ").strip()
    lines.insert(row_at + 1, f"| [{args.name}]({args.url}) | {cell_why} |")
    DOC_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"✓ 已写入「{args.section}」：{args.name}")
    print(f"  核验：200，标题「{result['title'][:48]}」")
    print(f"  分层：{LAYER_LABELS[layer_of(args.url)]}"
          + ("（新增域名默认按需查；想占固定时间就改 LAYERS）" if layer_of(args.url) == "on-demand" else ""))


def cmd_retire(args: argparse.Namespace) -> None:
    """按名称或地址移除一个来源。

    一行里可能并列多个链接（`[36氪](…) ／ [虎嗅](…)`）：这种情况只摘掉目标
    那一个，整行保留——直接删行会把另一个还在用的源一起干掉。
    """
    text = DOC_PATH.read_text(encoding="utf-8")
    lines = text.splitlines()
    target = args.name or args.url
    for index, line in enumerate(lines):
        row = ROW_RE.match(line)
        if not row:
            continue
        links = LINK_RE.findall(line)
        if not links:
            continue
        hit = None
        for name, url in links:
            if (args.name and args.name in name) or (args.url and args.url in url):
                hit = (name, url)
                break
        if not hit:
            continue

        if len(links) == 1:
            del lines[index]
            print(f"✓ 已移除整行：{hit[0]}（{hit[1]}）")
        else:
            # 只重建第一列（名称/链接列），说明列原文照抄。
            # 千万不要在这里对整行跑 `[／/|]` 替换——`https://` 里的 `//`
            # 会被当成并列分隔符，把地址改成 `https:／www…` 这种空链接。
            body = line[1:line.rindex("|")]           # 去掉首尾的 |
            cells = body.split("|")
            remaining = [f"[{n}]({u})" for n, u in links if (n, u) != hit]
            cells[0] = " " + " ／ ".join(remaining) + " "
            lines[index] = "|" + "|".join(cells) + "|"
            print(f"✓ 已从并列行中移除：{hit[0]}（{hit[1]}）")
            print(f"  该行保留：{'、'.join(n for n, _ in links if (n, _) != hit)}"
                  f" —— 删完请跑 check --offline 确认表格没坏")
        DOC_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("  如果它只是地址变了，用 add 把新地址加回来。")
        return
    fail(f"找不到这个来源：{target}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="资讯来源清单的体检与排期")
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="逐条实测链接并输出体检报告")
    p_check.add_argument("--offline", action="store_true", help="只解析不联网")
    p_check.add_argument("--proxy", default=os.environ.get("SOURCE_RADAR_PROXY", ""))
    p_check.set_defaults(func=cmd_check)

    p_list = sub.add_parser("list", help="按层或分类列出")
    p_list.add_argument("--layer", choices=list(LAYER_LABELS))
    p_list.add_argument("--section")
    p_list.set_defaults(func=cmd_list)

    p_plan = sub.add_parser("plan", help="按时间预算排本周阅读")
    p_plan.add_argument("--minutes", type=int, default=30)
    p_plan.set_defaults(func=cmd_plan)

    p_add = sub.add_parser("add", help="核验后把新源写进文档")
    p_add.add_argument("--url", required=True)
    p_add.add_argument("--name", required=True)
    p_add.add_argument("--section", required=True)
    p_add.add_argument("--why", required=True, help="订它解决什么（写不出就不该加）")
    p_add.add_argument("--proxy", default=os.environ.get("SOURCE_RADAR_PROXY", ""))
    p_add.set_defaults(func=cmd_add)

    p_retire = sub.add_parser("retire", help="删掉一个不再值得留的来源")
    p_retire.add_argument("--name")
    p_retire.add_argument("--url")
    p_retire.set_defaults(func=cmd_retire)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    main()
