import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from lyrics_sync.lyrics import flatten_units, parse_lyrics  # noqa: E402
from lyrics_sync.render import (  # noqa: E402
    format_lrc_time,
    format_plain_time,
    format_srt_time,
    format_tag_time,
    render_enhanced,
    render_lrc,
    render_srt,
)


def make_line(text, start=14.32, step=0.2, tail=0.3):
    """构造一行：第 k 个单元占 [start + k*step, start + (k+1)*step]，行尾加 tail。"""
    lines = parse_lyrics(text)
    units = flatten_units(lines)
    for k, u in enumerate(units):
        u.update(
            {
                "start": start + k * step,
                "end": start + (k + 1) * step,
                "source": "anchor",
                "sim": 1.0,
                "prob": 0.9,
            }
        )
    ln = lines[0]
    ln["units"] = units
    ln["start"] = units[0]["start"]
    ln["end"] = units[-1]["end"]
    ln["line_end"] = ln["end"] + tail
    return ln


def enhanced_body(line):
    """增强 LRC 的正文行（跳过头部标签行）。"""
    return render_enhanced([line], {}).strip().split("\n")[-1]


class TestTimeFormat(unittest.TestCase):
    def test_lrc_time(self):
        self.assertEqual(format_lrc_time(0), "[00:00.00]")
        self.assertEqual(format_lrc_time(14.32), "[00:14.32]")
        self.assertEqual(format_lrc_time(75.3), "[01:15.30]")

    def test_rollover(self):
        self.assertEqual(format_lrc_time(59.999), "[01:00.00]")

    def test_three_digit_minutes(self):
        self.assertEqual(format_lrc_time(6000), "[100:00.00]")

    def test_negative_clamped(self):
        self.assertEqual(format_lrc_time(-1.0), "[00:00.00]")

    def test_tag_and_plain(self):
        self.assertEqual(format_tag_time(14.32), "<00:14.32>")
        self.assertEqual(format_plain_time(14.32), "00:14.32")

    def test_srt_time(self):
        self.assertEqual(format_srt_time(3661.5), "01:01:01,500")


class TestRender(unittest.TestCase):
    def test_lrc_body_and_header(self):
        ln = make_line("夜色把城市")
        text = render_lrc([ln], {"title": "夜航星", "artist": "AI", "by": "lyrics-sync", "duration": 213.42})
        lines = text.strip().split("\n")
        self.assertEqual(lines[0], "[ti:夜航星]")
        self.assertIn("[ar:AI]", lines)
        self.assertIn("[offset:0]", lines)
        self.assertIn("[length:03:33]", lines)
        self.assertEqual(lines[-1], "[00:14.32]夜色把城市")

    def test_enhanced_line_structure(self):
        ln = make_line("夜色把城市")
        body = enhanced_body(ln)
        # [行开始]<首字开始>首字…
        self.assertTrue(body.startswith("[00:14.32]<00:14.32>夜"))
        self.assertTrue(body.endswith("<00:15.62>"))  # 行结束标签 = 末字结束 + tail
        # 尖括号标签数 = 单元数（逐字）+ 1（行结束）；行首用方括号
        self.assertEqual(body.count("<"), 5 + 1)
        self.assertIn("<00:14.52>色", body)

    def test_enhanced_keeps_punctuation_without_tag(self):
        ln = make_line("风吹过耳边 像谁在轻声唱")
        body = enhanced_body(ln)
        self.assertIn("边 <00:15.32>像", body)  # 空格原样输出、不挂标签
        self.assertEqual(body.count("<"), len(ln["units"]) + 1)

    def test_enhanced_word_gets_single_tag(self):
        ln = make_line("我 love 你")
        body = enhanced_body(ln)
        self.assertIn("<00:14.52>love", body)  # 英文按整词挂一个标签
        self.assertEqual(body.count("<"), 3 + 1)

    def test_header_values_are_escaped(self):
        ln = make_line("夜色把城市")
        text = render_lrc([ln], {"title": "A]B\nC", "artist": "X|Y", "by": "lyrics-sync"})
        lines = text.split("\n")
        self.assertEqual(lines[0], "[ti:A］B C]")
        self.assertEqual(lines[1], "[ar:X|Y]")
        self.assertIn("[by:lyrics-sync]", lines)

    def test_srt(self):
        ln = make_line("夜色把城市")
        blocks = render_srt([ln]).strip().split("\n")
        self.assertEqual(blocks[0], "1")
        self.assertEqual(blocks[1], "00:00:14,320 --> 00:00:15,620")
        self.assertEqual(blocks[2], "夜色把城市")

    def test_blank_lines_get_timestamps(self):
        a = make_line("第一段")
        b = make_line("第二段", start=20.0)
        b["blank_before"] = 2
        a["blank_after"] = 0
        text = render_lrc([a, b], {"duration": 60.0})
        body = text.strip().split("\n")
        self.assertEqual(body[-4], "[00:14.32]第一段")
        # 空行：只有时间戳，落在上一行行尾与下一行开始之间，且严格递增
        blanks = body[-3:-1]
        self.assertTrue(all(l.startswith("[") and l.endswith("]") for l in blanks))
        self.assertEqual(blanks[0], "[00:15.22]")  # 上一行 line_end = 末字结束 14.92 + tail 0.3
        self.assertLess(blanks[0], blanks[1])
        self.assertLess(blanks[1], body[-1][:10])
        # 增强 LRC 同样带时间戳
        enh = render_enhanced([a, b], {"duration": 60.0}).strip().split("\n")
        self.assertEqual(enh[-3:-1], blanks)

    def test_blank_lines_leading_and_trailing(self):
        a = make_line("第一段", start=10.0)
        a["blank_before"] = 1
        a["blank_after"] = 2
        body = render_lrc([a], {"duration": 60.0}).strip().split("\n")
        self.assertEqual(body[-4], "[00:00.00]")           # 段首空行从 0 开始
        self.assertEqual(body[-3], "[00:10.00]第一段")
        self.assertTrue(all(l.startswith("[") for l in body[-2:]))
        self.assertLess(body[-2], body[-1])

    def test_srt_has_no_blank_rows(self):
        a = make_line("第一段")
        b = make_line("第二段", start=20.0)
        b["blank_before"] = 2
        srt = render_srt([a, b])
        self.assertNotIn("\n\n\n", srt)


if __name__ == "__main__":
    unittest.main()
