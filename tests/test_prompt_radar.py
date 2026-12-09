"""prompt_radar 的确定性部分单测：frontmatter 解析、小节切分、校验、索引生成。

只测纯函数与临时文件 IO。真实 prompt_library/ 的结构由 RealLibraryTest 兜底。
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import prompt_radar as pr  # noqa: E402


VALID = """---
name: demo-prompt
scene: 当你要做某件具体的事，需要一个约束型提示词时用
tags: [demo, test]
updated: 2026-12-08
---

# 演示提示词

> 核心取舍：**换掉模型先给答案再解释的默认行为**。

## 提示词

```text
# 角色
你是审阅者。先给结论，再给依据，不要先说背景。你不负责让作者感觉良好，
你负责找出他上线之后会被叫起来处理的地方。

# 流程
## 第一步：先复述
用三句话复述你理解的任务：它在做什么、输入从哪来、输出去了哪。
理解不了就直接说理解不了，不要编一个理解然后继续往下走。

## 第二步：给结论
直接给结论，每条结论后面标出处（文件:行号）。标不出位置的结论删掉，
那说明你没找到问题只是有个感觉。

## 第三步：说没做什么
列出你这次没有检查的部分。这一段不能省，它划定了本次审查的可信范围。
```

## 变量说明

| 变量 | 填什么 | 不填会怎样 |
|---|---|---|
| `{{任务}}` | 具体任务 | 会退化成通用模板 |

## 设计要点

1. **先复述再回答** —— 不要求复述的话，模型会在没读懂的情况下继续给建议，
   你会收到一堆正确但无关的评论，浪费一轮对话。
2. **说没做什么** —— 不说范围的话，读者会以为"审过了就是安全的"，
   而实际只检查了其中一个文件。

## 已知局限

- 代码超过 500 行时会只看开头，需要分批。

## 实测记录

- 状态：未实测
- 模型：
- 任务：
- 结果：
"""


class FrontmatterTest(unittest.TestCase):
    def test_parses_meta(self) -> None:
        meta, body = pr.read_frontmatter(VALID)
        self.assertEqual(meta["name"], "demo-prompt")
        self.assertEqual(meta["tags"], ["demo", "test"])
        self.assertIn("# 演示提示词", body)

    def test_missing_frontmatter_returns_empty(self) -> None:
        meta, body = pr.read_frontmatter("# 只有正文\n")
        self.assertEqual(meta, {})
        self.assertIn("只有正文", body)


class SectionTest(unittest.TestCase):
    def test_skips_headings_inside_code_fence(self) -> None:
        """提示词正文自带 ## 第一步 / ## 第二步，切小节时不能被它们截断。"""
        _, body = pr.read_frontmatter(VALID)
        section = pr.section_of(body, "## 提示词")
        self.assertIn("## 第三步：说没做什么", section)
        self.assertNotIn("## 变量说明", section)

    def test_extract_prompt_block(self) -> None:
        _, body = pr.read_frontmatter(VALID)
        prompt = pr.extract_prompt_block(body)
        self.assertIn("你是审阅者", prompt)
        self.assertIn("## 第二步：给结论", prompt)
        self.assertNotIn("```", prompt)

    def test_unmeasured_detected(self) -> None:
        _, body = pr.read_frontmatter(VALID)
        self.assertTrue(pr.unmeasured(body))


class ValidateTest(unittest.TestCase):
    def _item(self, text: str = VALID, name: str = "demo.md") -> dict:
        meta, body = pr.read_frontmatter(text)
        return {"path": Path(name), "rel": name, "meta": meta, "body": body,
                "text": text, "prompt": pr.extract_prompt_block(body),
                "unmeasured": pr.unmeasured(body)}

    def test_valid_passes_with_only_unmeasured_warning(self) -> None:
        errors, warnings = pr.validate(self._item())
        self.assertEqual(errors, [])
        self.assertTrue(any("未实测" in w for w in warnings))

    def test_missing_frontmatter_is_error(self) -> None:
        errors, _ = pr.validate(self._item("# 无 frontmatter\n"))
        self.assertTrue(any("frontmatter" in e for e in errors))

    def test_bad_name_rejected(self) -> None:
        errors, _ = pr.validate(self._item(VALID.replace("name: demo-prompt", "name: DemoPrompt")))
        self.assertTrue(any("短横线" in e for e in errors))

    def test_short_scene_rejected(self) -> None:
        errors, _ = pr.validate(self._item(VALID.replace(
            "scene: 当你要做某件具体的事，需要一个约束型提示词时用", "scene: 测试")))
        self.assertTrue(any("scene" in e for e in errors))

    def test_missing_design_section_rejected(self) -> None:
        text = VALID.replace("## 设计要点", "## 随便写点")
        errors, _ = pr.validate(self._item(text))
        self.assertTrue(any("设计要点" in e for e in errors))

    def test_empty_limits_rejected(self) -> None:
        text = VALID.replace("## 已知局限\n\n- 代码超过 500 行时会只看开头，需要分批。",
                             "## 已知局限\n\n")
        errors, _ = pr.validate(self._item(text))
        self.assertTrue(any("已知局限" in e for e in errors))

    def test_limits_written_as_none_warns(self) -> None:
        """写"无"等于没实测过——这与"空着"不同，是警告不是错误。"""
        text = VALID.replace("## 已知局限\n\n- 代码超过 500 行时会只看开头，需要分批。",
                             "## 已知局限\n\n无")
        errors, warnings = pr.validate(self._item(text))
        self.assertEqual(errors, [])
        self.assertTrue(any("无" in w for w in warnings))

    def test_short_prompt_rejected(self) -> None:
        start = VALID.index("```text") + len("```text")
        end = VALID.index("```", start)
        text = VALID[:start] + "\n你是一个审阅者，请帮我审代码。\n" + VALID[end:]
        errors, _ = pr.validate(self._item(text))
        self.assertTrue(any("太短" in e for e in errors))

    def test_strict_turns_unmeasured_into_error(self) -> None:
        errors, _ = pr.validate(self._item(), strict=True)
        self.assertTrue(any("未实测" in e for e in errors))


class IndexTest(unittest.TestCase):
    def test_render_has_header_and_rows(self) -> None:
        meta, body = pr.read_frontmatter(VALID)
        item = {"path": Path("demo.md"), "rel": "demo.md", "meta": meta, "body": body,
                "text": VALID, "prompt": pr.extract_prompt_block(body), "unmeasured": True}
        table = pr.render_index([item])
        self.assertIn("| 提示词 | 什么时候用 | 实测 |", table)
        self.assertIn("[demo](demo.md)", table)
        self.assertIn("未实测", table)

    def test_scene_truncated_in_table(self) -> None:
        meta, body = pr.read_frontmatter(VALID)
        meta["scene"] = "很长的场景描述" * 20
        item = {"path": Path("demo.md"), "rel": "demo.md", "meta": meta, "body": body,
                "text": VALID, "prompt": "", "unmeasured": True}
        table = pr.render_index([item])
        self.assertIn("…", table)


class IndexWriteTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.lib = self.root / "prompt_library"
        self.lib.mkdir()
        (self.lib / "demo.md").write_text(VALID, encoding="utf-8")
        (self.lib / "README.md").write_text(
            "# 库\n\n## 目录\n\n"
            f"{pr.MARKER_BEGIN}\n旧内容\n{pr.MARKER_END}\n\n## 其它\n",
            encoding="utf-8")
        self.patches = [
            mock.patch.object(pr, "LIB_DIR", self.lib),
            mock.patch.object(pr, "INDEX_PATH", self.lib / "README.md"),
        ]
        for patcher in self.patches:
            patcher.start()

    def tearDown(self) -> None:
        for patcher in self.patches:
            patcher.stop()
        self.tmp.cleanup()

    def test_index_replaces_marker_block_only(self) -> None:
        with mock.patch("sys.stdout"):
            pr.cmd_index(Namespace())
        text = (self.lib / "README.md").read_text(encoding="utf-8")
        self.assertIn("[demo](demo.md)", text)
        self.assertNotIn("旧内容", text)
        self.assertIn("## 其它", text)  # 标记外的内容必须原样保留


class NewFileTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.lib = Path(self.tmp.name) / "prompt_library"
        self.lib.mkdir()
        self.patchers = [
            mock.patch.object(pr, "LIB_DIR", self.lib),
            mock.patch.object(pr, "INDEX_PATH", self.lib / "README.md"),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self) -> None:
        for p in self.patchers:
            p.stop()
        self.tmp.cleanup()

    def test_new_creates_file_with_frontmatter(self) -> None:
        with mock.patch("sys.stdout"):
            pr.cmd_new(Namespace(name="my-prompt", scene="当你要处理某个具体任务，需要一条带否定判据的约束型提示词时使用",
                                 tags="", file="", title="", tradeoff=""))
        text = (self.lib / "my-prompt.md").read_text(encoding="utf-8")
        self.assertIn("name: my-prompt", text)
        self.assertIn("## 提示词", text)

    def test_new_rejects_bad_name(self) -> None:
        with mock.patch("sys.stdout"), mock.patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                pr.cmd_new(Namespace(name="MyPrompt", scene="当你要处理某个具体任务，需要一条带否定判据的约束型提示词时使用",
                                     tags="", file="", title="", tradeoff=""))

    def test_new_rejects_short_scene(self) -> None:
        with mock.patch("sys.stdout"), mock.patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                pr.cmd_new(Namespace(name="my-prompt", scene="测试", tags="",
                                     file="", title="", tradeoff=""))


class RealLibraryTest(unittest.TestCase):
    """仓库里真实的提示词库必须始终通过校验（未实测只算警告）。"""

    def test_repository_library_is_valid(self) -> None:
        items = pr.load_all()
        self.assertGreater(len(items), 0)
        for item in items:
            errors, _ = pr.validate(item)
            self.assertEqual(errors, [], f"{item['rel']} 校验不通过：{errors}")

    def test_names_unique(self) -> None:
        names = [str(i["meta"].get("name", "")) for i in pr.load_all()]
        self.assertEqual(len(names), len(set(names)))

    def test_index_is_up_to_date(self) -> None:
        """README 的目录表必须与文件一致——手改表会在这里被抓到。"""
        text = pr.INDEX_PATH.read_text(encoding="utf-8")
        self.assertIn(pr.MARKER_BEGIN, text)
        self.assertIn(pr.MARKER_END, text)
        expected = pr.render_index(pr.load_all())
        self.assertIn(expected, text)


class StarPromptTest(unittest.TestCase):
    """明星提示词候选池的解析：卡片切块、跳过无正文、按热度排序。"""

    HTML = """
    <div id="prompt-2126754224843473374" data-likes="38154" data-date="2026-11-28" data-cat="prompt_amplification">
    <button data-copy="make this 100x faster
delete half the codebase">复制</button></div>
    <div id="prompt-2104744961904394699" data-likes="13595" data-date="2026-09-29" data-cat="intent_alignment">
    <button data-copy="restate in your own words what you think my goals are">复制</button></div>
    <div id="prompt-9999999999999999999"><span>没有正文</span></div>
    """

    def test_parses_cards_with_body(self) -> None:
        stars = pr.parse_star_prompts(self.HTML)
        self.assertEqual(len(stars), 2)
        self.assertEqual(stars[0]["id"], "2126754224843473374")

    def test_skips_card_without_copy_text(self) -> None:
        ids = {s["id"] for s in pr.parse_star_prompts(self.HTML)}
        self.assertNotIn("9999999999999999999", ids)

    def test_sorted_by_likes_desc(self) -> None:
        likes = [s["likes"] for s in pr.parse_star_prompts(self.HTML)]
        self.assertEqual(likes, sorted(likes, reverse=True))

    def test_summary_is_first_line(self) -> None:
        stars = pr.parse_star_prompts(self.HTML)
        self.assertEqual(stars[0]["summary"], "make this 100x faster")

    def test_library_origins_uses_origin_links(self) -> None:
        """已收判定靠 frontmatter 的 origin 里的推文 id，不靠比对正文。"""
        origins = pr.library_origins()
        self.assertIn("2128595523787431957", origins)   # 文本审计
        self.assertIn("2126754224843473374", origins)   # 夸张目标
        self.assertIn("2104744961904394699", origins)   # 复述意图


class IndexStarTagTest(unittest.TestCase):
    def test_star_prompt_gets_tag(self) -> None:
        meta, body = pr.read_frontmatter(VALID)
        meta["origin"] = "https://x.com/poteto/status/2126754224843473374"
        item = {"path": Path("demo.md"), "rel": "demo.md", "meta": meta, "body": body,
                "text": VALID, "prompt": "", "unmeasured": True}
        self.assertIn("| 明星 [demo](demo.md)", pr.render_index([item]))

    def test_own_prompt_has_no_tag(self) -> None:
        meta, body = pr.read_frontmatter(VALID)
        item = {"path": Path("demo.md"), "rel": "demo.md", "meta": meta, "body": body,
                "text": VALID, "prompt": "", "unmeasured": True}
        self.assertIn("| [demo](demo.md)", pr.render_index([item]))


if __name__ == "__main__":
    unittest.main()
