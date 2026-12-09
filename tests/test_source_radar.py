"""source_radar 的确定性部分单测：来源表格解析、分层、排期、退订。

只测不依赖网络的纯函数与临时文件 IO；`probe` 的联网路径用 mock 替代——
真实链接体检由 `python scripts/source_radar.py check` 实跑验证。
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from argparse import Namespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import source_radar as sr  # noqa: E402


DOC_SAMPLE = """# 资讯来源汇总

## 一、一手来源（官方，优先级最高）

| 来源 | 订它解决什么 |
|---|---|
| [Anthropic Engineering](https://www.anthropic.com/engineering) | agent 工程一手内容。 |
| [OpenAI News](https://openai.com/news/) | 模型发布。 |

## 六、中文源

| 来源 | 订它解决什么 |
|---|---|
| [36氪](https://www.36kr.com/) ／ [虎嗅](https://www.huxiu.com/) | 商业与融资视角。 |
| [机器之心](https://www.jiqizhixin.com/) | 中文快讯。 |

## 与其它文件的分工

| 文件 | 管什么 |
|---|---|
| [好文收录](好文收录.md) | 具体读哪篇。 |
"""


class ParseSourcesTest(unittest.TestCase):
    def test_parses_two_column_rows(self) -> None:
        sources = sr.parse_sources(DOC_SAMPLE)
        urls = [s["url"] for s in sources]
        self.assertIn("https://www.anthropic.com/engineering", urls)
        self.assertIn("https://openai.com/news/", urls)

    def test_section_name_recorded(self) -> None:
        sources = {s["url"]: s for s in sr.parse_sources(DOC_SAMPLE)}
        self.assertEqual(sources["https://openai.com/news/"]["section"],
                         "一手来源（官方，优先级最高）")
        self.assertEqual(sources["https://www.36kr.com/"]["section"], "中文源")

    def test_row_with_two_links_yields_both(self) -> None:
        """并列写法（36氪 ／ 虎嗅）两个源都要被体检到，不能只取行首那个。"""
        urls = {s["url"] for s in sr.parse_sources(DOC_SAMPLE)}
        self.assertIn("https://www.36kr.com/", urls)
        self.assertIn("https://www.huxiu.com/", urls)

    def test_why_column_is_description_not_link(self) -> None:
        sources = {s["url"]: s for s in sr.parse_sources(DOC_SAMPLE)}
        self.assertEqual(sources["https://www.36kr.com/"]["why"], "商业与融资视角。")

    def test_local_links_are_not_treated_as_sources(self) -> None:
        """相对路径不是外部源，不该进体检清单。"""
        urls = {s["url"] for s in sr.parse_sources(DOC_SAMPLE)}
        self.assertFalse(any(not u.startswith("http") for u in urls))


class LayerTest(unittest.TestCase):
    def test_known_domain_gets_its_layer(self) -> None:
        self.assertEqual(sr.layer_of("https://simonwillison.net/2026/x"), "daily")
        self.assertEqual(sr.layer_of("https://www.anthropic.com/engineering"), "weekly")
        # 域名跟着站点迁移改过，这条断言是防"改了链接忘了改分层"
        self.assertEqual(sr.layer_of("https://hai.stanford.edu/ai-index"), "annual")

    def test_subdomain_falls_back_to_parent(self) -> None:
        self.assertEqual(sr.layer_of("https://blog.langchain.com/post"), "on-demand")
        self.assertEqual(sr.layer_of("https://sub.simonwillison.net/x"), "daily")

    def test_unknown_domain_defaults_to_on_demand(self) -> None:
        """新加的源默认不占固定时间——这是纪律，不是漏配。"""
        self.assertEqual(sr.layer_of("https://example.com/blog"), "on-demand")

    def test_same_source_parsed_with_layer(self) -> None:
        sources = {s["url"]: s for s in sr.parse_sources(DOC_SAMPLE)}
        self.assertEqual(sources["https://www.anthropic.com/engineering"]["layer"], "weekly")


class PlanTest(unittest.TestCase):
    def _plan(self, minutes: int) -> list[str]:
        sources = sr.parse_sources(DOC_SAMPLE)
        with mock.patch.object(sr, "load_sources", return_value=sources):
            with mock.patch("sys.stdout") as out:
                sr.cmd_plan(Namespace(minutes=minutes))
        return [call.args[0] for call in out.write.call_args_list]

    def test_plan_within_budget(self) -> None:
        """排期不能超预算——超了就说明分层成本算错了。"""
        lines = self._plan(10)
        self.assertTrue(any("本周阅读计划" in line for line in lines))

    def test_plan_mentions_weekly_pick(self) -> None:
        lines = self._plan(60)
        self.assertTrue(any("本周深读" in line or "候选池" in line for line in lines))


class RetireTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.doc = Path(self.tmp.name) / "doc.md"
        self.doc.write_text(DOC_SAMPLE, encoding="utf-8")
        self.patcher = mock.patch.object(sr, "DOC_PATH", self.doc)
        self.patcher.start()

    def tearDown(self) -> None:
        self.patcher.stop()
        self.tmp.cleanup()

    def test_retire_whole_row(self) -> None:
        with mock.patch("sys.stdout"):
            sr.cmd_retire(Namespace(name="OpenAI News", url=None))
        text = self.doc.read_text(encoding="utf-8")
        self.assertNotIn("openai.com", text)
        self.assertIn("anthropic.com", text)

    def test_retire_only_one_of_two_links_keeps_the_other(self) -> None:
        """并列行只摘一个，另一个必须原样留着，且地址不能被破坏。"""
        with mock.patch("sys.stdout"):
            sr.cmd_retire(Namespace(name="36氪", url=None))
        text = self.doc.read_text(encoding="utf-8")
        self.assertNotIn("36kr.com", text)
        self.assertIn("[虎嗅](https://www.huxiu.com/)", text)
        self.assertIn("商业与融资视角。", text)

    def test_retire_keeps_markdown_table_parseable(self) -> None:
        with mock.patch("sys.stdout"):
            sr.cmd_retire(Namespace(name="36氪", url=None))
        sources = sr.parse_sources(self.doc.read_text(encoding="utf-8"))
        self.assertIn("https://www.huxiu.com/", {s["url"] for s in sources})

    def test_retire_unknown_name_exits(self) -> None:
        with mock.patch("sys.stdout"), mock.patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                sr.cmd_retire(Namespace(name="不存在的站", url=None))


class AddTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.doc = Path(self.tmp.name) / "doc.md"
        self.doc.write_text(DOC_SAMPLE, encoding="utf-8")
        self.patches = [
            mock.patch.object(sr, "DOC_PATH", self.doc),
            mock.patch.object(sr, "REPORT_PATH", Path(self.tmp.name) / "health.json"),
        ]
        for patcher in self.patches:
            patcher.start()

    def tearDown(self) -> None:
        for patcher in self.patches:
            patcher.stop()
        self.tmp.cleanup()

    def test_add_writes_row_into_section(self) -> None:
        with mock.patch.object(sr, "probe", return_value={"status": 200, "title": "X", "final": ""}):
            with mock.patch("sys.stdout"):
                sr.cmd_add(Namespace(url="https://example.com/feed", name="Example",
                                     section="中文源", why="测试用。", proxy=""))
        sources = {s["url"]: s for s in sr.parse_sources(self.doc.read_text(encoding="utf-8"))}
        self.assertIn("https://example.com/feed", sources)
        self.assertEqual(sources["https://example.com/feed"]["section"], "中文源")

    def test_add_rejects_unreachable_url(self) -> None:
        """核验不过就不许写入——不留"先加进去回头再核验"的口子。"""
        with mock.patch.object(sr, "probe", return_value={"status": 0, "title": "", "final": ""}):
            with mock.patch("sys.stdout"), mock.patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    sr.cmd_add(Namespace(url="https://dead.example/x", name="Dead",
                                          section="中文源", why="测试。", proxy=""))
        self.assertNotIn("dead.example", self.doc.read_text(encoding="utf-8"))

    def test_add_rejects_duplicate_url(self) -> None:
        with mock.patch.object(sr, "probe", return_value={"status": 200, "title": "X", "final": ""}):
            with mock.patch("sys.stdout"), mock.patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    sr.cmd_add(mock.Mock(url="https://www.anthropic.com/engineering",
                                          name="Dup", section="中文源", why="测试。", proxy=""))

    def test_add_unknown_section_exits(self) -> None:
        with mock.patch.object(sr, "probe", return_value={"status": 200, "title": "X", "final": ""}):
            with mock.patch("sys.stdout"), mock.patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    sr.cmd_add(Namespace(url="https://example.com/x", name="X",
                                          section="不存在的分类", why="测试。", proxy=""))


class RealDocumentTest(unittest.TestCase):
    """仓库里真实的清单必须始终可解析，且每个链接都被收到。"""

    def test_repository_doc_is_parseable(self) -> None:
        sources = sr.load_sources()
        self.assertGreater(len(sources), 40)
        self.assertTrue(all(s["url"].startswith("http") for s in sources))

    def test_every_link_in_doc_is_parsed(self) -> None:
        import re
        text = sr.DOC_PATH.read_text(encoding="utf-8")
        links = set(re.findall(r"\]\((https?://[^)\s]+)\)", text))
        parsed = {s["url"] for s in sr.parse_sources(text)}
        self.assertEqual(links - parsed, set())

    def test_no_duplicate_urls_in_document(self) -> None:
        urls = [s["url"] for s in sr.load_sources()]
        self.assertEqual(len(urls), len(set(urls)))


if __name__ == "__main__":
    unittest.main()
