import argparse
import contextlib
import copy
import io
import pathlib
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from lyrics_sync.cli import _apply_overrides, _format_error, _resolve_lang, build_parser, main  # noqa: E402
from lyrics_sync.config import DEFAULTS, load_config  # noqa: E402


def make_args(**overrides):
    ns = argparse.Namespace(
        lang=None,
        model=None,
        engine=None,
        device=None,
        compute_type=None,
        shift=None,
        drop_unknown_markers=None,
        keep_square_brackets=None,
        keep_blank_lines=None,
        enhanced=None,
        srt=None,
        vtt=None,
        vad=None,
    )
    for key, value in overrides.items():
        setattr(ns, key, value)
    return ns


def load_with_lyrics_language(language):
    with tempfile.TemporaryDirectory() as td:
        cfg_path = pathlib.Path(td) / "config.yaml"
        cfg_path.write_text(f"lyrics:\n  language: {language}\n", encoding="utf-8")
        return load_config(str(cfg_path))


class TestLangOverride(unittest.TestCase):
    def test_cli_lang_overrides_lyrics_language(self):
        """config 里固定了 lyrics.language 时，命令行 --lang 仍是最高优先级。"""
        cfg = load_with_lyrics_language("zh")
        _apply_overrides(cfg, make_args(lang="ja"))
        self.assertEqual(cfg["asr"]["language"], "ja")
        self.assertEqual(cfg["lyrics"]["language"], "ja")
        self.assertEqual(_resolve_lang(cfg, "こんにちは世界"), "ja")

    def test_cli_lang_auto_resolves_by_text(self):
        cfg = load_with_lyrics_language("zh")
        _apply_overrides(cfg, make_args(lang="auto"))
        self.assertEqual(_resolve_lang(cfg, "東京タワー きみと"), "ja")
        self.assertEqual(_resolve_lang(cfg, "夜色把城市"), "zh")

    def test_config_language_still_used_without_cli_flag(self):
        cfg = load_with_lyrics_language("ja")
        _apply_overrides(cfg, make_args())
        self.assertEqual(_resolve_lang(cfg, "夜色把城市"), "ja")


class TestVadOverride(unittest.TestCase):
    def test_vad_and_no_vad_are_tri_state(self):
        parser = build_parser()
        base = ["run", "--audio", "a.wav", "--lyrics", "l.txt", "--outdir", "out"]
        self.assertIsNone(parser.parse_args(base).vad)
        self.assertTrue(parser.parse_args(base + ["--vad"]).vad)
        self.assertFalse(parser.parse_args(base + ["--no-vad"]).vad)

    def test_no_vad_overrides_config_true(self):
        cfg = copy.deepcopy(DEFAULTS)
        cfg["asr"]["vad_filter"] = True
        _apply_overrides(cfg, make_args(vad=False))
        self.assertFalse(cfg["asr"]["vad_filter"])

    def test_vad_enables_filter(self):
        cfg = copy.deepcopy(DEFAULTS)
        cfg["asr"]["vad_filter"] = False
        _apply_overrides(cfg, make_args(vad=True))
        self.assertTrue(cfg["asr"]["vad_filter"])

    def test_absent_flag_keeps_config(self):
        cfg = copy.deepcopy(DEFAULTS)
        cfg["asr"]["vad_filter"] = True
        _apply_overrides(cfg, make_args())
        self.assertTrue(cfg["asr"]["vad_filter"])


class TestCliErrors(unittest.TestCase):
    def test_format_called_process_error_keeps_stderr_tail(self):
        exc = subprocess.CalledProcessError(
            1,
            ["ffmpeg", "-i", "bad.mp3"],
            stderr="ffmpeg version 9\nframe=1\nline3\nError opening input\nConversion failed\n",
        )
        msg = _format_error(exc)
        self.assertIn("退出码 1", msg)
        self.assertIn("ffmpeg -i bad.mp3", msg)
        self.assertIn("Conversion failed", msg)
        self.assertNotIn("ffmpeg version", msg)

    def test_missing_config_returns_code_2_without_traceback(self):
        with tempfile.TemporaryDirectory() as td:
            missing = pathlib.Path(td) / "nope.yaml"
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = main(
                    [
                        "realign", "--asr", "a.json", "--lyrics", "l.txt",
                        "--outdir", td, "--config", str(missing),
                    ]
                )
            self.assertEqual(rc, 2)
            self.assertIn("[error]", err.getvalue())
            self.assertNotIn("Traceback", err.getvalue())

    def test_invalid_yaml_returns_code_2(self):
        with tempfile.TemporaryDirectory() as td:
            bad = pathlib.Path(td) / "bad.yaml"
            bad.write_text("report: [unclosed\n", encoding="utf-8")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = main(
                    [
                        "realign", "--asr", "a.json", "--lyrics", "l.txt",
                        "--outdir", td, "--config", str(bad),
                    ]
                )
            self.assertEqual(rc, 2)
            self.assertIn("[error]", err.getvalue())


if __name__ == "__main__":
    unittest.main()
