#!/usr/bin/env python3
"""prompt_radar —— 提示词库的确定性部分。

真相源是每个提示词文件自己的 frontmatter 与正文，本脚本做三件模型做不稳的事：
校验结构、生成目录、按模板建新文件。

    python scripts/prompt_radar.py check          # 校验所有提示词文件
    python scripts/prompt_radar.py check --strict # 未实测也当错误
    python scripts/prompt_radar.py index          # 重新生成 README 的目录表
    python scripts/prompt_radar.py new --name ... --scene ...
    python scripts/prompt_radar.py stats

判断部分（这条提示词值不值得收、写得对不对）不在脚本里——那是 SKILL.md 的事。
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LIB_DIR = REPO_ROOT / "prompt_library"
INDEX_PATH = LIB_DIR / "README.md"

def display_path(path: Path) -> str:
    """尽量用相对仓库根的路径显示，便于阅读；不在仓库内则退回绝对路径。"""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


REQUIRED_FIELDS = ("name", "scene", "tags", "updated")
REQUIRED_SECTIONS = ("## 提示词", "## 设计要点", "## 已知局限", "## 实测记录")
# 这四问过不了就不该进库，所以把这些小节也算成结构的一部分
RECOMMENDED_SECTIONS = ("## 变量说明",)

NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
TABLE_HEAD = "| 提示词 | 什么时候用 | 实测 |\n|---|---|---|"
MARKER_BEGIN = "<!-- INDEX:BEGIN 由 scripts/prompt_radar.py index 生成，勿手改 -->"
MARKER_END = "<!-- INDEX:END -->"


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------
def read_frontmatter(text: str) -> tuple[dict, str]:
    """解析 YAML frontmatter。只认 `key: value` 与 `key: [a, b]`，不引第三方库。"""
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end < 0:
        return {}, text
    block = text[3:end].strip()
    body = text[end + 4:].lstrip("\n")
    meta: dict = {}
    for line in block.splitlines():
        if not line.strip() or line.strip().startswith("#"):
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            meta[key.strip()] = [v.strip() for v in value[1:-1].split(",") if v.strip()]
        else:
            meta[key.strip()] = value
    return meta, body


# 库里的非提示词文档：索引、来源清单之类。它们不是提示词，不参与 frontmatter 校验，
# 也不进目录表——但放在同一个目录里方便一起看。
NON_PROMPT_DOCS = {"readme.md", "明星提示词来源.md"}


def iter_prompt_files() -> list[Path]:
    return sorted(p for p in LIB_DIR.glob("*.md") if p.name.lower() not in NON_PROMPT_DOCS)


def section_of(body: str, heading: str) -> str:
    """取某个 `## 标题` 到下一个**真实** `## ` 之间的内容。

    不能简单地找下一个 `\n## `：提示词正文往往自己就带 `## 第一步` 这种标题，
    而它是包在 ``` 代码块里的。直接切会把提示词截断一半——校验就会误报
    "提示词里没有代码块"，实际是脚本把代码块切开了。
    """
    start = body.find(heading)
    if start < 0:
        return ""
    index = start + len(heading)
    in_fence = False
    for line in body[index:].splitlines(keepends=True):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        elif not in_fence and line.startswith("## "):
            return body[start:index]
        index += len(line)
    return body[start:]


def extract_prompt_block(body: str) -> str:
    """从「## 提示词」小节里取出第一个代码块的内容。"""
    section = section_of(body, "## 提示词")
    match = re.search(r"```(?:text|markdown|md)?\n(.*?)```", section, re.S)
    return match.group(1) if match else ""


def unmeasured(body: str) -> bool:
    section = section_of(body, "## 实测记录")
    return "未实测" in section or not section


def load_all() -> list[dict]:
    items = []
    for path in iter_prompt_files():
        text = path.read_text(encoding="utf-8")
        meta, body = read_frontmatter(text)
        items.append({
            "path": path,
            "rel": path.name,
            "meta": meta,
            "body": body,
            "text": text,
            "prompt": extract_prompt_block(body),
            "unmeasured": unmeasured(body),
        })
    return items


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------
def validate(item: dict, strict: bool = False) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    meta, body, rel = item["meta"], item["body"], item["rel"]

    if not meta:
        errors.append("缺 frontmatter（文件必须以 --- 开头，含 name/scene/tags/updated）")
        return errors, warnings

    for field in REQUIRED_FIELDS:
        if not meta.get(field):
            errors.append(f"frontmatter 缺 {field}")

    name = meta.get("name", "")
    if name and not NAME_RE.match(str(name)):
        errors.append(f"name 必须是短横线小写标识（当前 {name!r}）")

    scene = meta.get("scene", "")
    if scene:
        if len(scene) < 20:
            errors.append(f"scene 太短（{len(scene)} 字）：要写清“什么时候用这个提示词”")
        if len(scene) > 120:
            warnings.append(f"scene 偏长（{len(scene)} 字），它要显示在目录表里，建议压到 60 字内")

    updated = str(meta.get("updated", ""))
    if updated and not re.match(r"^\d{4}-\d{2}-\d{2}$", updated):
        errors.append(f"updated 必须是 YYYY-MM-DD（当前 {updated!r}）")

    for heading in REQUIRED_SECTIONS:
        if heading not in body:
            errors.append(f"缺小节 {heading}")

    for heading in RECOMMENDED_SECTIONS:
        if heading not in body:
            warnings.append(f"缺小节 {heading}（变量说明能让别人知道该改哪里）")

    if not item["prompt"].strip():
        errors.append("「## 提示词」里没有代码块，或代码块为空")
    else:
        length = len(item["prompt"])
        if length < 200:
            errors.append(f"提示词只有 {length} 字，太短——短提示词不需要做成资产")
        if length > 6000:
            warnings.append(f"提示词 {length} 字，偏长：检查是不是把说明书一起写进去了")

    # 设计要点必须真的对应失效，而不是空话
    design = section_of(body, "## 设计要点")
    design_text = re.sub(r"^## 设计要点", "", design).strip()
    if not design_text:
        errors.append("「## 设计要点」是空的：要写清每条指令在防哪种错")
    elif len(design_text) < 80:
        warnings.append("「## 设计要点」偏短，可能只写了套话")

    # 已知局限写"无"等于没实测过
    limits = section_of(body, "## 已知局限")
    limits_text = re.sub(r"^## 已知局限", "", limits).strip()
    if not limits_text:
        errors.append("「## 已知局限」是空的：没有局限说明还没用够")
    elif limits_text in ("无", "暂无", "没有"):
        warnings.append("「## 已知局限」写成了“无”，按约定这等于没实测过")

    if item["unmeasured"]:
        if strict:
            errors.append("未实测（--strict 模式下未实测算不通过）")
        else:
            warnings.append("未实测：上线用之前先补一条真实记录")

    return errors, warnings


def cmd_check(args: argparse.Namespace) -> None:
    items = load_all()
    if not items:
        print(f"✗ {LIB_DIR.name}/ 下没有提示词文件")
        sys.exit(1)

    total_errors = 0
    total_warnings = 0
    print(f"校验 {len(items)} 个提示词文件\n")
    for item in items:
        errors, warnings = validate(item, args.strict)
        total_errors += len(errors)
        total_warnings += len(warnings)
        flag = "✗" if errors else ("⚠" if warnings else "✓")
        print(f"  {flag} {item['rel']}")
        for error in errors:
            print(f"      ERROR {error}")
        for warning in warnings:
            print(f"      WARN  {warning}")
        total_warnings += 0

    names = [str(i["meta"].get("name", "")) for i in items if i["meta"].get("name")]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        total_errors += len(dupes)
        print(f"\n  ✗ frontmatter name 重复：{sorted(dupes)}")

    print(f"\n{len(items)} 个文件：{total_errors} ERROR / {total_warnings} WARN")
    if total_errors:
        sys.exit(1)
    print("通过")


# ---------------------------------------------------------------------------
# 生成目录
# ---------------------------------------------------------------------------
def render_index(items: list[dict]) -> str:
    rows = [TABLE_HEAD]
    for item in sorted(items, key=lambda i: str(i["meta"].get("name", ""))):
        label = item["path"].stem
        scene = str(item["meta"].get("scene", ""))
        # 目录表要短：超过 60 字截断，完整描述在文件里
        short = scene if len(scene) <= 60 else scene[:58] + "…"
        status = "未实测" if item["unmeasured"] else "已实测"
        # 有 origin 的是收录来的公开提示词，标一下来源类型，别和自己的原创混在一起
        tag = "明星 " if str(item["meta"].get("origin", "")).strip() else ""
        rows.append(f"| {tag}[{label}]({item['rel']}) | {short} | {status} |")
    return "\n".join(rows)


def cmd_index(args: argparse.Namespace) -> None:
    items = load_all()
    text = INDEX_PATH.read_text(encoding="utf-8")
    table = render_index(items)

    if MARKER_BEGIN in text and MARKER_END in text:
        head = text.split(MARKER_BEGIN)[0]
        tail = text.split(MARKER_END)[1]
        text = f"{head}{MARKER_BEGIN}\n{table}\n{MARKER_END}{tail}"
    else:
        # 兼容没有标记的旧文件：替换掉第一张以「| 提示词 |」开头的表
        pattern = re.compile(r"\| 提示词 \|.*?\n(?:\|.*\n)+", re.S)
        if pattern.search(text):
            text = pattern.sub(table + "\n", text, count=1)
        else:
            fail("README.md 里找不到目录表，也没有 INDEX 标记；先手动加一个表头")

    INDEX_PATH.write_text(text, encoding="utf-8", newline="\n")
    print(f"✓ 已重新生成目录表（{len(items)} 条）→ {display_path(INDEX_PATH)}")
    unmeasured = sum(1 for i in items if i["unmeasured"])
    if unmeasured:
        print(f"  ⚠ 其中 {unmeasured} 条未实测")


def cmd_stats(args: argparse.Namespace) -> None:
    items = load_all()
    unmeasured = [i["rel"] for i in items if i["unmeasured"]]
    lengths = [(i["rel"], len(i["prompt"])) for i in items]
    print(f"提示词 {len(items)} 条，已实测 {len(items) - len(unmeasured)} 条\n")
    print("篇幅：")
    for rel, length in sorted(lengths, key=lambda x: -x[1]):
        print(f"  {length:>5} 字  {rel}")
    if unmeasured:
        print("\n未实测：")
        for rel in unmeasured:
            print(f"  · {rel}")


# ---------------------------------------------------------------------------
# 明星提示词候选池
# ---------------------------------------------------------------------------
STARS_URL = "https://poteto.fyi/en/prompts"
STARS_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
# 直连失败时兜底走的代理，理由同 source_radar：直连失败不等于源不存在
DEFAULT_PROXY = os.environ.get("PROMPT_RADAR_PROXY", "http://127.0.0.1:7897")


def fetch_stars_html(url: str, proxy: str = "", timeout: int = 40) -> str:
    import ssl
    import urllib.request

    routes = [proxy] if proxy else ["", DEFAULT_PROXY]
    last: Exception | None = None
    for route in routes:
        handlers = [urllib.request.HTTPSHandler(context=ssl._create_unverified_context())]
        if route:
            handlers.append(urllib.request.ProxyHandler({"http": route, "https": route}))
        opener = urllib.request.build_opener(*handlers)
        try:
            request = urllib.request.Request(url, headers={"User-Agent": STARS_UA})
            with opener.open(request, timeout=timeout) as response:
                return response.read(2_000_000).decode(
                    response.headers.get_content_charset() or "utf-8", "replace")
        except Exception as error:  # noqa: BLE001 - 网络异常形态很多
            last = error
    raise RuntimeError(f"{url} 抓取失败：{last}")


def parse_star_prompts(html_text: str) -> list[dict]:
    """按卡片 id 切块，抽出点赞/日期/类别/逐字正文。

    不用 DOM 解析器：页面是 Next.js 静态输出，卡片以 `id="prompt-<推文id>"` 锚定，
    正文在 `data-copy` 属性里（"复制原文"按钮复制的内容）。正则够用且不引依赖。
    """
    import html as html_mod

    chunks = re.split(r'id="prompt-(\d{15,25})"', html_text)
    stars: list[dict] = []
    for index in range(1, len(chunks), 2):
        tweet_id, chunk = chunks[index], chunks[index + 1][:12000]
        body = re.search(r'data-copy="([^"]{20,8000})"', chunk)
        if not body:
            continue
        likes = re.search(r'data-likes="(\d+)"', chunk)
        day = re.search(r'data-date="([\d-]+)"', chunk)
        category = re.search(r'data-cat="([a-z_]+)"', chunk)
        text = html_mod.unescape(body.group(1))
        first_line = next((line for line in text.splitlines() if line.strip()), "")
        stars.append({
            "id": tweet_id,
            "date": day.group(1) if day else "",
            "likes": int(likes.group(1)) if likes else 0,
            "category": category.group(1) if category else "",
            "text": text,
            "summary": re.sub(r"\s+", " ", first_line).strip()[:90],
        })
    stars.sort(key=lambda s: -s["likes"])
    return stars


def library_origins() -> set[str]:
    """用「原帖推文 id」判断是否已收，而不是比正文相似度。

    正文会被有意改写（加变量、补约束），比正文一定误判。
    frontmatter 的 `origin` 是稳定的判定依据。
    """
    origins: set[str] = set()
    for item in load_all():
        for tweet_id in re.findall(r"status/(\d{15,25})", str(item["meta"].get("origin", ""))):
            origins.add(tweet_id)
    return origins


def cmd_stars(args: argparse.Namespace) -> None:
    try:
        html_text = fetch_stars_html(STARS_URL, args.proxy)
    except RuntimeError as error:
        fail(str(error))

    stars = parse_star_prompts(html_text)
    if not stars:
        fail("页面抓到了但没解析出提示词——页面结构可能已变，先人工看一眼")

    origins = library_origins()
    fresh = [s for s in stars if s["id"] not in origins]
    collected = len(stars) - len(fresh)
    if args.limit:
        fresh = fresh[:args.limit]

    print(f"{STARS_URL}")
    print(f"共 {len(stars)} 条：本库已收 {collected} 条，未收 {len(stars) - collected} 条")
    if collected == 0:
        print("（判定依据是 frontmatter 的 origin 里的推文 id；新收的条目要写上 origin 才会被认出来）")
    print(f"\n{'热度':>7}  {'日期':<11}{'类别':<22}摘要")
    for star in fresh:
        print(f"{star['likes']:>7}  {star['date']:<11}{star['category']:<22}{star['summary'][:56]}")

    if not args.limit and fresh:
        print("\n热度只是候选门槛之一，收不收还要过 README 的四问。")
        print("值得收 → 在 frontmatter 写 origin（原帖链接）后入库，下次自动归入「已收」。")




# ---------------------------------------------------------------------------
# 建新文件
# ---------------------------------------------------------------------------
TEMPLATE = """---
name: {name}
scene: {scene}
tags: [{tags}]
updated: {updated}
---

# {title}

> 核心取舍：**{tradeoff}**

## 提示词

```text
（把提示词正文写在这里，用 {{{{变量}}}} 标出需要替换的部分）
```

## 变量说明

| 变量 | 填什么 | 不填会怎样 |
|---|---|---|
| `{{{{变量}}}}` | | |

## 设计要点

1. **（这条指令在防哪种错）** —— 写清不加这句会出什么问题，而不是描述这句写了什么。

## 已知局限

- （什么情况下它不管用）

## 实测记录

- 状态：未实测
- 模型：
- 任务：
- 结果：
"""


def cmd_new(args: argparse.Namespace) -> None:
    if not NAME_RE.match(args.name):
        fail(f"--name 必须是短横线小写（当前 {args.name!r}），例如 code-adversarial-review")
    if len(args.scene) < 20:
        fail("--scene 太短，要写清“什么时候用这个提示词”（至少 20 字）")
    if args.name in {str(i["meta"].get("name", "")) for i in load_all()}:
        fail(f"name 已存在：{args.name}")

    slug = args.file or args.name
    path = LIB_DIR / f"{slug}.md"
    if path.exists():
        fail(f"文件已存在：{path.name}")

    path.write_text(TEMPLATE.format(
        name=args.name,
        scene=args.scene,
        tags=args.tags or args.name.split("-")[0],
        updated=date.today().isoformat(),
        title=args.title or args.scene.split("，")[0][:30],
        tradeoff=args.tradeoff or "补上这条提示词要换掉的那个默认行为，以及代价是什么",
    ), encoding="utf-8", newline="\n")
    print(f"✓ 已创建 {display_path(path)}")
    print("  下一步：把提示词正文、变量说明、设计要点（每条对应一种失效）写完，再跑 check")


def fail(msg: str) -> None:
    print(f"✗ {msg}", file=sys.stderr)
    sys.exit(1)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="提示词库的校验与索引")
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="校验所有提示词文件的结构")
    p_check.add_argument("--strict", action="store_true", help="未实测也算错误")
    p_check.set_defaults(func=cmd_check)

    p_index = sub.add_parser("index", help="重新生成 README 的目录表")
    p_index.set_defaults(func=cmd_index)

    p_stats = sub.add_parser("stats", help="看篇幅与实测覆盖率")
    p_stats.set_defaults(func=cmd_stats)

    p_stars = sub.add_parser("stars", help="抓明星提示词候选池，标出已收/未收")
    p_stars.add_argument("--limit", type=int, default=0, help="只看前 N 条")
    p_stars.add_argument("--proxy", default="")
    p_stars.set_defaults(func=cmd_stars)

    p_new = sub.add_parser("new", help="按模板创建一个新提示词文件")
    p_new.add_argument("--name", required=True, help="短横线小写标识，如 code-review")
    p_new.add_argument("--scene", required=True, help="什么时候用（会显示在目录表）")
    p_new.add_argument("--tags", default="", help="逗号分隔")
    p_new.add_argument("--file", default="", help="文件名（默认同 name）")
    p_new.add_argument("--title", default="")
    p_new.add_argument("--tradeoff", default="")
    p_new.set_defaults(func=cmd_new)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    main()
