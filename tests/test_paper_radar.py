"""paper_radar 的确定性部分单测：RSS 解析、打分、Markdown 表格的解析/渲染/校验。

只测不依赖网络的纯函数与临时文件 IO；`fetch` 的联网路径由实跑验证。
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import paper_radar as pr  # noqa: E402


RSS_SAMPLE = """<?xml version="1.0" encoding="UTF-8"?>
<rss xmlns:arxiv="http://arxiv.org/schemas/atom"
     xmlns:dc="http://purl.org/dc/elements/1.1/" version="2.0">
  <channel>
    <title>cs.AI updates on arXiv.org</title>
    <item>
      <title>A Harness for Agent Loops</title>
      <link>https://arxiv.org/abs/2611.00001</link>
      <description>arXiv:2611.00001v1 Announce Type: new
Abstract: We study agent loop termination with tool use under budget.</description>
      <guid isPermaLink="false">oai:arXiv.org:2611.00001v1</guid>
      <category>cs.AI</category>
      <category>cs.CL</category>
      <pubDate>Tue, 01 Dec 2026 00:00:00 -0500</pubDate>
      <arxiv:announce_type>new</arxiv:announce_type>
      <dc:creator>Ada Lovelace, Alan Turing</dc:creator>
    </item>
    <item>
      <title>Diffusion Models for Image Synthesis</title>
      <link>https://arxiv.org/abs/2611.00002</link>
      <description>arXiv:2611.00002v1 Announce Type: cross
Abstract: We train a diffusion model on images.</description>
      <guid isPermaLink="false">oai:arXiv.org:2611.00002v1</guid>
      <category>cs.CV</category>
      <arxiv:announce_type>cross</arxiv:announce_type>
      <dc:creator>Someone Else</dc:creator>
    </item>
  </channel>
</rss>
"""

LONG_ENOUGH = "它解决了 agent 在长对话里忘记任务进度的问题，方法是把状态搬到结构化对象里，落地时可以直接把 loop 的终止判据外置成可检查的状态字段。"


def row(**overrides) -> dict:
    base = {
        "date": "2026-11-30",
        "title": "A Harness for Agent Loops",
        "url": "https://arxiv.org/abs/2611.00001",
        "type": "harness",
        "conclusion": LONG_ENOUGH,
    }
    base.update(overrides)
    return base


class ParseRssTest(unittest.TestCase):
    def test_parses_id_url_authors_and_abstract(self) -> None:
        items = pr.parse_rss(RSS_SAMPLE.encode("utf-8"))
        self.assertEqual(len(items), 2)
        first = items[0]
        self.assertEqual(first["id"], "2611.00001")
        self.assertEqual(first["url"], "https://arxiv.org/abs/2611.00001")
        self.assertEqual(first["authors"], ["Ada Lovelace", "Alan Turing"])
        self.assertEqual(first["categories"], ["cs.AI", "cs.CL"])
        self.assertEqual(first["announce_type"], "new")
        self.assertEqual(first["published"], "2026-12-01")
        self.assertIn("agent loop termination", first["abstract"])

    def test_abstract_excludes_announce_type_line(self) -> None:
        items = pr.parse_rss(RSS_SAMPLE.encode("utf-8"))
        self.assertNotIn("Announce Type", items[0]["abstract"])

    def test_bad_xml_raises(self) -> None:
        with self.assertRaises(ET.ParseError):
            pr.parse_rss(b"<rss><channel>")


class ScoreItemTest(unittest.TestCase):
    def test_title_hit_outweighs_abstract_hit(self) -> None:
        self.assertGreater(
            pr.score_item({"title": "a harness for agents", "abstract": ""})[0],
            pr.score_item({"title": "something", "abstract": "we build a harness"})[0],
        )

    def test_topics_deduplicated_and_sorted(self) -> None:
        _, _, topics = pr.score_item({"title": "harness and tool use", "abstract": "tool use and harness"})
        self.assertEqual(topics, sorted(set(topics)))

    def test_unrelated_paper_scores_zero(self) -> None:
        self.assertEqual(pr.score_item({"title": "Diffusion Models", "abstract": "images only"})[0], 0)


class RenderAndParseTest(unittest.TestCase):
    def test_round_trip_preserves_rows(self) -> None:
        text = pr.render_index([row()], "2026-12-02")
        entries, updated = pr.parse_index(text)
        self.assertEqual(updated, "2026-12-02")
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["type"], "harness")
        self.assertEqual(entries[0]["url"], "https://arxiv.org/abs/2611.00001")
        self.assertEqual(entries[0]["conclusion"], LONG_ENOUGH)

    def test_render_escapes_pipe_and_newline(self) -> None:
        text = pr.render_index([row(conclusion=LONG_ENOUGH + " 竖线 | 换行\n第二行")], "2026-12-02")
        self.assertIn("｜", text)
        self.assertNotIn("| 换行", text)

    def test_render_includes_type_heading_and_nav(self) -> None:
        text = pr.render_index([row()], "2026-12-02")
        self.assertIn("## 脚手架与循环 `harness`", text)
        self.assertIn("#harness", text)
        self.assertIn("## 最近收录", text)

    def test_empty_type_section_is_omitted(self) -> None:
        text = pr.render_index([row()], "2026-12-02")
        self.assertNotIn("## 安全与可控 `safety`", text)

    def test_render_is_deterministic(self) -> None:
        entries = [row(), row(url="https://arxiv.org/abs/2611.00002", date="2026-11-01")]
        self.assertEqual(pr.render_index(entries, "2026-12-02"),
                         pr.render_index(list(reversed(entries)), "2026-12-02"))


class SortTest(unittest.TestCase):
    def test_newest_first_within_type(self) -> None:
        entries = [
            row(url="https://arxiv.org/abs/2611.00001", date="2026-01-01"),
            row(url="https://arxiv.org/abs/2611.00002", date="2026-11-01"),
        ]
        self.assertEqual(pr.sort_entries(entries)[0]["date"], "2026-11-01")

    def test_types_follow_declared_order(self) -> None:
        entries = [row(type="training"), row(type="basics")]
        self.assertEqual([e["type"] for e in pr.sort_entries(entries)], ["basics", "training"])

    def test_sort_and_check_agree(self) -> None:
        """排序函数与"是否已排序"的判定必须是同一个，否则 sort 完 check 还会喊没排序。"""
        entries = [row(type="memory"), row(type="basics", date="2026-10-01")]
        self.assertEqual(pr.sort_entries(pr.sort_entries(entries)), pr.sort_entries(entries))
        self.assertEqual(pr.sort_entries(entries), pr.sort_entries(list(reversed(entries))))


class ValidateTest(unittest.TestCase):
    def test_clean_row_passes(self) -> None:
        errors, warnings = pr.validate([row()])
        self.assertEqual(errors, [])
        self.assertEqual(warnings, [])

    def test_unknown_type_is_error(self) -> None:
        errors, _ = pr.validate([row(type="awesome")])
        self.assertTrue(any("类型不在枚举内" in e for e in errors))

    def test_duplicate_arxiv_id_is_error(self) -> None:
        errors, _ = pr.validate([row(), row()])
        self.assertTrue(any("重复" in e for e in errors))

    def test_non_arxiv_url_is_error(self) -> None:
        errors, _ = pr.validate([row(url="https://example.com/paper")])
        self.assertTrue(any("arXiv abs" in e for e in errors))

    def test_bad_date_is_error(self) -> None:
        errors, _ = pr.validate([row(date="2026-13-01")])
        self.assertTrue(any("日期" in e for e in errors))

    def test_short_conclusion_is_error(self) -> None:
        errors, _ = pr.validate([row(conclusion="研究 Agent 记忆")])
        self.assertTrue(any("结论只有" in e for e in errors))

    def test_long_conclusion_is_warning_only(self) -> None:
        errors, warnings = pr.validate([row(conclusion="长" * (pr.MAX_CONCLUSION + 1))])
        self.assertEqual(errors, [])
        self.assertTrue(any("偏长" in w for w in warnings))


class AddTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.patches = [
            mock.patch.object(pr, "PAPERS_DIR", self.root),
            mock.patch.object(pr, "INDEX_PATH", self.root / "README.md"),
            mock.patch.object(pr, "INBOX_DIR", self.root / "inbox"),
        ]
        for patcher in self.patches:
            patcher.start()

    def tearDown(self) -> None:
        for patcher in self.patches:
            patcher.stop()
        self.tmp.cleanup()

    def _rows_file(self, rows: list[dict]) -> str:
        path = self.root / "rows.json"
        path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        return str(path)

    def test_add_writes_grouped_table(self) -> None:
        with mock.patch.object(sys, "stdout"):
            pr.cmd_add(mock.Mock(file=self._rows_file([row()])))
        text = pr.INDEX_PATH.read_text(encoding="utf-8")
        self.assertIn("## 脚手架与循环 `harness`", text)
        self.assertIn("2611.00001", text)

    def test_add_rejects_short_conclusion_and_writes_nothing(self) -> None:
        rows = self._rows_file([row(conclusion="太短")])
        with mock.patch.object(sys, "stdout"), mock.patch.object(sys, "stderr"):
            with self.assertRaises(SystemExit):
                pr.cmd_add(mock.Mock(file=rows))
        self.assertFalse(pr.INDEX_PATH.exists())

    def test_add_skips_duplicate_id(self) -> None:
        rows = self._rows_file([row()])
        with mock.patch.object(sys, "stdout"):
            pr.cmd_add(mock.Mock(file=rows))
            pr.cmd_add(mock.Mock(file=rows))
        entries, _ = pr.parse_index(pr.INDEX_PATH.read_text(encoding="utf-8"))
        self.assertEqual(len(entries), 1)


class RealCatalogTest(unittest.TestCase):
    """仓库里真实目录必须始终通过校验，且已是排好序的状态。"""

    def test_repository_catalog_is_valid(self) -> None:
        entries, _ = pr.load_index()
        errors, _ = pr.validate(entries)
        self.assertEqual(errors, [])
        self.assertGreater(len(entries), 0)

    def test_repository_catalog_is_sorted(self) -> None:
        entries, _ = pr.load_index()
        self.assertEqual(entries, pr.sort_entries(entries))


if __name__ == "__main__":
    unittest.main()
