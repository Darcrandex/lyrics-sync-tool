import copy
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from lyrics_sync.config import DEFAULTS  # noqa: E402
from lyrics_sync.report import build_report_md, compute_line_metrics, write_reports  # noqa: E402


def make_cfg(**report_overrides):
    cfg = copy.deepcopy(DEFAULTS)
    cfg["report"].update(report_overrides)
    return cfg


def anchor(sim=1.0, prob=0.9, disp="字"):
    return {
        "display": disp, "norm": disp, "type": "han", "start": 1.0, "end": 1.5,
        "source": "anchor", "sim": sim, "prob": prob,
    }


def interp(disp="字"):
    return {
        "display": disp, "norm": disp, "type": "han", "start": 1.5, "end": 2.0,
        "source": "interp", "sim": 0.0, "prob": 0.0,
    }


def make_line(units, raw="歌词"):
    return {"no": 1, "raw_text": raw, "start": 1.0, "end": 2.0, "units": units}


class TestLineMetrics(unittest.TestCase):
    def test_strong_anchors_are_ok(self):
        line = make_line([anchor() for _ in range(5)])
        m = compute_line_metrics(line, make_cfg())
        self.assertEqual(m["judgement"], "OK")
        self.assertEqual(m["weak_anchor_ratio"], 0.0)
        self.assertEqual(m["low_prob_ratio"], 0.0)
        self.assertEqual(m["note"], "—")

    def test_low_weak_ratio_keeps_ok(self):
        """3/10 弱锚点（未达 0.4）+ 2/10 低置信（未达 0.3）：不因少数异常翻级。"""
        units = [anchor(sim=0.7, prob=0.4) for _ in range(2)]
        units += [anchor(sim=0.7) for _ in range(1)]
        units += [anchor() for _ in range(7)]
        m = compute_line_metrics(make_line(units), make_cfg())
        self.assertEqual(m["judgement"], "OK")
        self.assertAlmostEqual(m["weak_anchor_ratio"], 0.3)
        self.assertAlmostEqual(m["low_prob_ratio"], 0.2)
        self.assertEqual(m["note"], "—")

    def test_weak_anchor_ratio_triggers_warn(self):
        # 平均相似度 0.85 高于 warn_sim，但一半锚点是弱锚点 → WARN
        units = [anchor(sim=0.7) for _ in range(5)] + [anchor() for _ in range(5)]
        m = compute_line_metrics(make_line(units), make_cfg())
        self.assertEqual(m["judgement"], "WARN")
        self.assertAlmostEqual(m["mean_sim"], 0.85)
        self.assertIn("弱锚点 5/10", m["note"])
        self.assertIn("低置信 0/10", m["note"])

    def test_weak_anchor_ratio_triggers_check(self):
        units = [anchor(sim=0.7) for _ in range(6)] + [anchor() for _ in range(4)]
        m = compute_line_metrics(make_line(units), make_cfg())
        self.assertEqual(m["judgement"], "CHECK")

    def test_low_prob_ratio_triggers_warn(self):
        # 平均概率仍高（0.81），但 3/10 锚点识别置信度 < 0.5 → WARN
        units = [anchor(prob=0.3) for _ in range(3)] + [anchor() for _ in range(7)]
        m = compute_line_metrics(make_line(units), make_cfg())
        self.assertEqual(m["judgement"], "WARN")
        self.assertAlmostEqual(m["low_prob_ratio"], 0.3)
        self.assertIn("低置信 3/10", m["note"])

    def test_low_prob_ratio_triggers_check(self):
        units = [anchor(prob=0.2) for _ in range(5)] + [anchor() for _ in range(5)]
        m = compute_line_metrics(make_line(units), make_cfg())
        self.assertEqual(m["judgement"], "CHECK")

    def test_thresholds_are_configurable(self):
        units = [anchor(sim=0.7) for _ in range(4)] + [anchor() for _ in range(6)]
        self.assertEqual(compute_line_metrics(make_line(units), make_cfg())["judgement"], "WARN")
        strict = make_cfg(warn_weak_ratio=0.5, check_weak_ratio=0.8)
        self.assertEqual(compute_line_metrics(make_line(units), strict)["judgement"], "OK")

    def test_all_interp_is_check(self):
        line = make_line([interp(), interp()])
        m = compute_line_metrics(line, make_cfg())
        self.assertEqual(m["judgement"], "CHECK")
        self.assertEqual(m["weak_anchor_ratio"], 0.0)


class TestReportMarkdown(unittest.TestCase):
    def _enriched(self, raw_text="a | b", note_extra=None):
        line = make_line([anchor(), anchor()], raw=raw_text)
        line["no"] = 1
        metrics = compute_line_metrics(line, make_cfg())
        if note_extra is not None:
            metrics["note"] = note_extra
        line.update(metrics)
        return [line]

    def test_pipe_in_lyrics_and_note_is_escaped(self):
        md = build_report_md(self._enriched(note_extra="x | y"), {"title": "T"})
        self.assertIn("| 弱锚点率 | 低置信率 |", md)
        self.assertIn("a \\| b", md)
        self.assertIn("x \\| y", md)

    def test_metrics_persisted_in_json(self):
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            md_path, json_path = write_reports(self._enriched(), {"title": "T"}, td, make_cfg())
            self.assertTrue(md_path.is_file())
            data = json.loads(json_path.read_text(encoding="utf-8"))
            row = data["lines"][0]
            self.assertIn("weak_anchor_ratio", row)
            self.assertIn("low_prob_ratio", row)
            self.assertIn("0.00", md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
