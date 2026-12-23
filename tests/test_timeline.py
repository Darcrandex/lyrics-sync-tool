import copy
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from lyrics_sync.config import DEFAULTS  # noqa: E402
from lyrics_sync.lyrics import flatten_units, parse_lyrics  # noqa: E402
from lyrics_sync.timeline import apply_shift, build_timeline, enforce_monotonic  # noqa: E402


def make_cfg(**timeline_overrides):
    cfg = copy.deepcopy(DEFAULTS)
    cfg["timeline"].update(timeline_overrides)
    return cfg


def units_with_times(spec):
    """spec: [(line_no, display, start, end), ...]"""
    out = []
    for line_no, disp, start, end in spec:
        out.append(
            {
                "line_no": line_no,
                "unit_index": len([u for u in out if u["line_no"] == line_no]),
                "display": disp,
                "norm": disp,
                "type": "han",
                "pinyin": "",
                "disp_start": 0,
                "disp_end": 1,
                "start": start,
                "end": end,
                "source": "anchor",
                "sim": 1.0,
                "prob": 0.9,
            }
        )
    return out


class TestMonotonic(unittest.TestCase):
    def test_starts_become_non_decreasing(self):
        units = units_with_times([(1, "a", 5.0, 5.5), (1, "b", 3.0, 3.5), (1, "c", 4.0, 4.5)])
        enforce_monotonic(units, min_char_gap=0.06, duration=10.0)
        starts = [u["start"] for u in units]
        self.assertEqual(starts, sorted(starts))
        for u in units:
            self.assertGreaterEqual(u["end"], u["start"])

    def test_tiny_gap_spread(self):
        units = units_with_times(
            [(1, "a", 1.0, 1.0), (1, "b", 1.0, 1.0), (1, "c", 1.0, 1.0)]
        )
        enforce_monotonic(units, min_char_gap=0.06, duration=10.0)
        starts = [u["start"] for u in units]
        self.assertGreater(starts[1] - starts[0], 0.0)
        self.assertGreater(starts[2] - starts[1], 0.0)

    def test_clamped_to_duration(self):
        units = units_with_times([(1, "a", 9.5, 12.0)])
        enforce_monotonic(units, min_char_gap=0.06, duration=10.0)
        self.assertLessEqual(units[0]["end"], 10.0)

    def test_shift(self):
        units = units_with_times([(1, "a", 1.0, 2.0)])
        apply_shift(units, shift=0.5, duration=10.0)
        self.assertAlmostEqual(units[0]["start"], 1.5)
        apply_shift(units, shift=-5.0, duration=10.0)
        self.assertAlmostEqual(units[0]["start"], 0.0)  # 截断到 >= 0


class TestBuildTimeline(unittest.TestCase):
    def _lines(self, text):
        return parse_lyrics(text)

    def test_line_times_and_tail(self):
        lines = self._lines("第一行\n第二行")
        units = units_with_times(
            [
                (1, "第", 0.0, 0.5), (1, "一", 0.5, 1.0), (1, "行", 1.0, 1.5),
                (2, "第", 5.0, 5.5), (2, "二", 5.5, 6.0), (2, "行", 6.0, 6.5),
            ]
        )
        out = build_timeline(lines, units, duration=20.0, cfg=make_cfg())
        self.assertAlmostEqual(out[0]["start"], 0.0)
        self.assertAlmostEqual(out[0]["end"], 1.5)
        self.assertAlmostEqual(out[1]["start"], 5.0)
        # tail = min(0.35, 0.4 * (5.0 - 1.5)) = 0.35
        self.assertAlmostEqual(out[0]["line_end"], 1.85)
        self.assertLess(out[0]["line_end"], out[1]["start"])
        # 最后一行 tail = min(1.0, 20 - 6.5)
        self.assertAlmostEqual(out[1]["line_end"], 7.5)

    def test_tail_never_crosses_next_line(self):
        lines = self._lines("第一行\n第二行")
        units = units_with_times(
            [(1, "第", 0.0, 1.0), (1, "行", 1.0, 2.0), (2, "第", 2.05, 2.5), (2, "行", 2.5, 3.0)]
        )
        out = build_timeline(lines, units, duration=10.0, cfg=make_cfg())
        self.assertLess(out[0]["line_end"], out[1]["start"])

    def test_min_line_gap_pushes_later_line(self):
        lines = self._lines("第一行\n第二行")
        units = units_with_times(
            [(1, "第", 1.0, 1.1), (1, "行", 1.1, 1.2), (2, "第", 1.05, 1.15), (2, "行", 1.15, 1.25)]
        )
        out = build_timeline(lines, units, duration=10.0, cfg=make_cfg(line_min_gap=0.25))
        self.assertGreaterEqual(out[1]["start"] - out[0]["start"], 0.25 - 1e-9)

    def test_min_line_gap_push_stays_within_duration(self):
        """行距推移撞到音频末尾：截断到 duration，保持单调、不越界。"""
        lines = self._lines("第一行\n第二行")
        units = units_with_times(
            [(1, "第", 0.9, 0.92), (1, "行", 0.92, 0.94), (2, "第", 0.95, 0.97), (2, "行", 0.97, 0.99)]
        )
        out = build_timeline(lines, units, duration=1.0, cfg=make_cfg(line_min_gap=0.25))
        self.assertLessEqual(out[1]["start"], 1.0)
        self.assertGreaterEqual(out[1]["start"], out[0]["start"])
        for ln in out:
            self.assertGreaterEqual(ln["start"], 0.0)
            self.assertLessEqual(ln["line_end"], 1.0)
            self.assertGreaterEqual(ln["line_end"], ln["start"])
        starts = [u["start"] for u in units]
        self.assertEqual(starts, sorted(starts))
        for u in units:
            self.assertLessEqual(u["start"], 1.0)
            self.assertGreaterEqual(u["end"], u["start"])

    def test_shift_applied_via_cfg(self):
        lines = self._lines("第一行")
        units = units_with_times([(1, "第", 1.0, 1.5), (1, "行", 1.5, 2.0)])
        cfg = make_cfg()
        cfg["_shift"] = 0.15
        out = build_timeline(lines, units, duration=10.0, cfg=cfg)
        self.assertAlmostEqual(out[0]["start"], 1.15)

    def test_real_lyrics_units_are_reused(self):
        lines = self._lines("夜色把城市")
        units = flatten_units(lines)
        for k, u in enumerate(units):
            u.update({"start": k * 0.5, "end": (k + 1) * 0.5, "source": "anchor", "sim": 1.0, "prob": 0.9})
        out = build_timeline(lines, units, duration=10.0, cfg=make_cfg())
        self.assertEqual(len(out[0]["units"]), 5)
        self.assertAlmostEqual(out[0]["start"], 0.0)


if __name__ == "__main__":
    unittest.main()
