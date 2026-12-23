import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from lyrics_sync.lyrics import (  # noqa: E402
    build_initial_prompt,
    clean_inline_markers,
    is_structure_marker,
    parse_lyrics,
    to_pinyin,
    tokenize,
)


class TestLyricsParsing(unittest.TestCase):
    def test_drop_structure_markers(self):
        text = (
            "[Verse]\n夜色把城市的灯都点亮\n【副歌】\n（间奏）\n"
            "[00:12.00]\n[ti:夜航星]\n我在人海里寻找一个方向\n"
        )
        lines = parse_lyrics(text)
        self.assertEqual(
            [ln["raw_text"] for ln in lines],
            ["夜色把城市的灯都点亮", "我在人海里寻找一个方向"],
        )
        self.assertEqual([ln["no"] for ln in lines], [1, 2])

    def test_unknown_bracket_line_kept_by_default(self):
        # 未知圆括号内容默认保留，避免误删真实歌词
        self.assertFalse(is_structure_marker("（啦啦啦）"))
        self.assertTrue(is_structure_marker("（啦啦啦）", drop_unknown=True))

    def test_square_brackets_always_dropped(self):
        # 中括号内容是给 AI 的制作说明，默认一律删除（整行）
        text = "[Intro]\n[Music Box and Soft Room Tone]\n東京の夜に君と歩く\n[End]\n"
        lines = parse_lyrics(text)
        self.assertEqual([ln["raw_text"] for ln in lines], ["東京の夜に君と歩く"])
        # 未知内容也一样删
        self.assertFalse(is_structure_marker("[啦啦啦]"))

    def test_square_brackets_inline_dropped(self):
        self.assertEqual(clean_inline_markers("风吹过耳边[Soft, Storytelling] 像谁在轻声唱"),
                         "风吹过耳边 像谁在轻声唱")
        self.assertEqual(clean_inline_markers("我爱你[真的]"), "我爱你")
        # 全角中括号同样处理
        self.assertEqual(clean_inline_markers("我爱你［真的］"), "我爱你")
        # 关闭开关后保留
        self.assertEqual(clean_inline_markers("我爱你[真的]", drop_square=False), "我爱你[真的]")

    def test_square_brackets_spanning_lines(self):
        # 未闭合的中括号跨行：直到闭合符之前的内容全部丢弃
        text = "第一行\n[制作说明开始\n第二行\n第三行\n说明结束]\n第四行\n"
        lines = parse_lyrics(text)
        self.assertEqual([ln["raw_text"] for ln in lines], ["第一行", "第四行"])

    def test_square_brackets_can_be_kept(self):
        # 开启保留后，方括号整行按歌词处理（含 [Intro] 这类段落标记词）
        lines = parse_lyrics("[Intro]\n真歌词\n", cfg={"drop_square_brackets": False})
        self.assertEqual([ln["raw_text"] for ln in lines], ["[Intro]", "真歌词"])
        lines = parse_lyrics("[Music Box]\n真歌词\n", cfg={"drop_square_brackets": False})
        self.assertEqual([ln["raw_text"] for ln in lines], ["[Music Box]", "真歌词"])
        # LRC 元信息标签与纯时间戳仍作为元数据丢弃，不进歌词
        lines = parse_lyrics("[ti:夜航星]\n[00:12.00]\n真歌词\n", cfg={"drop_square_brackets": False})
        self.assertEqual([ln["raw_text"] for ln in lines], ["真歌词"])

    def test_inline_markers_removed(self):
        self.assertEqual(clean_inline_markers("风吹过耳边[间奏] 像谁在轻声唱（副歌）"),
                         "风吹过耳边 像谁在轻声唱")
        # 圆括号内不是标记词时保留
        self.assertEqual(clean_inline_markers("我爱你（真的）"), "我爱你（真的）")

    def test_blank_lines_kept_as_sections(self):
        text = "\n第一段第一行\n第一段第二行\n\n第二段第一行\n\n\n第三段\n\n"
        lines = parse_lyrics(text)
        # 段首 1 个、段间 1 个、段间 2 个、段尾 2 个（全部保留）
        self.assertEqual([ln["blank_before"] for ln in lines], [1, 0, 1, 2])
        self.assertEqual(lines[-1].get("blank_after"), 2)

    def test_blank_lines_not_reset_by_dropped_markers(self):
        # 被丢弃的标记行不影响空行归属：空行仍算作“这一段之前”
        text = "第一行\n\n[Verse 2]\n第二行\n"
        lines = parse_lyrics(text)
        self.assertEqual([ln["raw_text"] for ln in lines], ["第一行", "第二行"])
        self.assertEqual([ln["blank_before"] for ln in lines], [0, 1])

    def test_blank_lines_can_be_disabled(self):
        lines = parse_lyrics("第一行\n\n第二行\n", cfg={"keep_blank_lines": False})
        self.assertEqual([ln["blank_before"] for ln in lines], [0, 0])
        self.assertEqual(lines[-1].get("blank_after"), 0)

    def test_timestamp_prefix_stripped(self):
        lines = parse_lyrics("[00:14.32]夜色把城市的灯都点亮")
        self.assertEqual(lines[0]["raw_text"], "夜色把城市的灯都点亮")

    def test_empty_and_punctuation_lines_dropped(self):
        lines = parse_lyrics("\n\n。。。\n\n真歌词\n")
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["raw_text"], "真歌词")

    def test_mixed_tokenization(self):
        text = "我 love 你 don't 2024"
        units = tokenize(text)
        self.assertEqual([u["norm"] for u in units], ["我", "love", "你", "dont", "2024"])
        self.assertEqual([u["type"] for u in units], ["han", "word", "han", "word", "word"])
        for u in units:
            self.assertEqual(text[u["disp_start"]:u["disp_end"]], u["display"])

    def test_unit_line_mapping(self):
        lines = parse_lyrics("第一行\n第二行")
        self.assertEqual([u["line_no"] for u in lines[0]["units"]], [1, 1, 1])
        self.assertEqual([u["unit_index"] for u in lines[1]["units"]], [0, 1, 2])

    def test_pinyin(self):
        self.assertEqual(to_pinyin("星"), "xing")
        self.assertEqual(to_pinyin("在"), "zai")
        self.assertEqual(to_pinyin("再"), "zai")  # 同音
        self.assertEqual(to_pinyin("a"), "")

    def test_initial_prompt(self):
        lines = parse_lyrics("第一行歌词\n第二行歌词\n第三行歌词")
        prompt = build_initial_prompt(lines, max_chars=12)
        self.assertTrue(prompt.startswith("第一行歌词"))
        self.assertLessEqual(len(prompt), 12)


if __name__ == "__main__":
    unittest.main()
