import copy
import pathlib
import sys
import tempfile
import types
import unittest
import wave
from unittest import mock

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from lyrics_sync.config import DEFAULTS  # noqa: E402
from lyrics_sync.transcribe import (  # noqa: E402
    NORM_VERSION,
    _run_faster_whisper,
    _run_mlx_whisper,
    load_asr,
    load_audio_16k,
    normalize_words,
    save_asr,
)


def write_wav(path, rate, seconds=0.1):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(rate * seconds))


class TestLoadAudio(unittest.TestCase):
    def test_standard_16k_wav_read_directly(self):
        with tempfile.TemporaryDirectory() as td:
            src = pathlib.Path(td) / "tone.wav"
            write_wav(src, 16000)
            audio = load_audio_16k(src)
            self.assertEqual(len(audio), 1600)
            self.assertEqual([p.name for p in pathlib.Path(td).iterdir()], ["tone.wav"])

    def test_other_rate_wav_leaves_no_temp_files(self):
        """非 16k 音频转码时，临时 WAV 不应残留在输入文件所在目录。"""
        with tempfile.TemporaryDirectory() as td:
            src = pathlib.Path(td) / "tone8k.wav"
            write_wav(src, 8000)
            try:
                audio = load_audio_16k(src)
            except RuntimeError as exc:  # pragma: no cover - 环境无 ffmpeg 时跳过
                self.skipTest(f"ffmpeg 不可用: {exc}")
            self.assertGreater(len(audio), 0)
            self.assertEqual([p.name for p in pathlib.Path(td).iterdir()], ["tone8k.wav"])


class TestMlxBackend(unittest.TestCase):
    def test_mlx_transcribe_receives_decoded_array(self):
        """MLX 后端与 faster-whisper 一致：喂自行解码的 16k 数组，而不是文件路径。"""
        captured = {}

        fake_mod = types.ModuleType("mlx_whisper")

        def fake_transcribe(audio, **kwargs):
            captured["audio"] = audio
            captured["kwargs"] = kwargs
            return {
                "segments": [{"words": [{"word": " hi", "start": 0.1, "end": 0.2, "probability": 0.9}]}],
                "language": "en",
            }

        fake_mod.transcribe = fake_transcribe
        cfg = copy.deepcopy(DEFAULTS)
        cfg["asr"]["language"] = "en"
        arr = np.zeros(1600, dtype=np.float32)
        with mock.patch.dict(sys.modules, {"mlx_whisper": fake_mod}), mock.patch(
            "lyrics_sync.transcribe.load_audio_16k", return_value=arr
        ):
            raw, meta = _run_mlx_whisper("whatever.mp3", cfg, "")
        self.assertIs(captured["audio"], arr)
        self.assertEqual(captured["kwargs"]["language"], "en")
        self.assertEqual(raw[0]["text"], " hi")
        self.assertAlmostEqual(meta["audio_duration"], 0.1)


class TestFasterWhisperLocalModel(unittest.TestCase):
    """本地已有模型时应离线加载，避免联网校验/重复下载；平铺模型目录直接使用。"""

    def _run(self, cfg):
        captured = {}

        class FakeWhisperModel:
            def __init__(self, model_arg, **kwargs):
                captured["model_arg"] = model_arg
                captured["kwargs"] = kwargs

            def transcribe(self, audio, **kwargs):
                return iter([]), types.SimpleNamespace(language="ja", duration=0.5)

        fake_mod = types.ModuleType("faster_whisper")
        fake_mod.WhisperModel = FakeWhisperModel
        arr = np.zeros(1600, dtype=np.float32)
        with mock.patch.dict(sys.modules, {"faster_whisper": fake_mod}), mock.patch(
            "lyrics_sync.transcribe.load_audio_16k", return_value=arr
        ), mock.patch("lyrics_sync.transcribe.resolve_device", return_value=("cpu", "int8")):
            raw, meta = _run_faster_whisper("whatever.mp3", cfg, "")
        return captured, raw, meta

    def test_cached_hf_model_uses_local_files_only(self):
        with tempfile.TemporaryDirectory() as td:
            cache = pathlib.Path(td)
            repo_dir = cache / "models--Systran--faster-whisper-large-v3"
            snap = repo_dir / "snapshots" / "rev1"
            snap.mkdir(parents=True)
            for name in ("config.json", "model.bin", "tokenizer.json", "preprocessor_config.json", "vocabulary.json"):
                (snap / name).write_text("x", encoding="utf-8")
            (repo_dir / "refs").mkdir()
            (repo_dir / "refs" / "main").write_text("rev1", encoding="utf-8")
            cfg = copy.deepcopy(DEFAULTS)
            cfg["asr"]["model_cache_dir"] = str(cache)
            cfg["asr"]["language"] = "ja"
            captured, raw, meta = self._run(cfg)
        self.assertEqual(captured["model_arg"], "large-v3")
        self.assertTrue(captured["kwargs"]["local_files_only"])
        self.assertEqual(captured["kwargs"]["download_root"], str(cache))
        self.assertEqual(meta["language"], "ja")
        self.assertEqual(raw, [])

    def test_no_cache_keeps_online_download(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = copy.deepcopy(DEFAULTS)
            cfg["asr"]["model_cache_dir"] = str(pathlib.Path(td))
            cfg["asr"]["language"] = "ja"
            captured, _, _ = self._run(cfg)
        self.assertNotIn("local_files_only", captured["kwargs"])

    def test_asr_model_flat_dir_used_directly(self):
        with tempfile.TemporaryDirectory() as td:
            model_dir = pathlib.Path(td) / "faster-whisper-large-v3"
            model_dir.mkdir()
            (model_dir / "model.bin").write_text("x", encoding="utf-8")
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            cfg = copy.deepcopy(DEFAULTS)
            cfg["asr"]["model"] = str(model_dir)
            cfg["asr"]["language"] = "ja"
            captured, _, _ = self._run(cfg)
        self.assertEqual(captured["model_arg"], str(model_dir.resolve()))
        self.assertTrue(captured["kwargs"]["local_files_only"])


class TestNormalizeAndLoadAsr(unittest.TestCase):
    def test_normalize_words_splits_time_and_skips_blank(self):
        raw = [
            {"text": "  ", "start": 0.0, "end": 1.0},
            {"text": "夜色", "start": 1.0, "end": 2.0, "probability": 0.5},
        ]
        words = normalize_words(raw, "zh")
        self.assertEqual([w["text"] for w in words], ["夜", "色"])
        self.assertEqual([w["idx"] for w in words], [0, 1])
        self.assertAlmostEqual(words[0]["start"], 1.0)
        self.assertAlmostEqual(words[0]["end"], 1.5)
        self.assertAlmostEqual(words[1]["end"], 2.0)
        self.assertEqual(words[0]["prob"], 0.5)
        self.assertFalse(words[0]["degenerate"])

    def test_short_span_marks_degenerate(self):
        words = normalize_words(
            [{"text": "ab", "start": 1.0, "end": 1.001, "prob": 0.9}], "en", min_duration=0.02
        )
        self.assertEqual(len(words), 1)
        self.assertTrue(words[0]["degenerate"])

    def test_bad_prob_falls_back_to_one(self):
        words = normalize_words([{"text": "go", "start": 0.0, "end": 0.5, "prob": "oops"}], "en")
        self.assertEqual(words[0]["prob"], 1.0)

    def test_load_asr_rebuilds_when_norm_version_stale(self):
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "asr.json"
            data = {
                "meta": {"unit_language": "ja", "norm_version": NORM_VERSION - 1},
                "words": [
                    {"text": "君", "norm": "WRONG", "type": "han", "start": 0.0, "end": 0.2, "prob": 1.0}
                ],
            }
            save_asr(path, data)
            loaded = load_asr(path)
        self.assertEqual(loaded["meta"]["norm_version"], NORM_VERSION)
        self.assertNotEqual(loaded["words"][0]["norm"], "WRONG")
        self.assertEqual(loaded["words"][0]["norm"], "君")

    def test_load_asr_explicit_lang_rebuilds_units(self):
        raw = [{"text": "君", "start": 0.0, "end": 0.2, "prob": 1.0}]
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "asr.json"
            save_asr(
                path,
                {
                    "meta": {"unit_language": "zh", "norm_version": NORM_VERSION},
                    "words": raw,
                },
            )
            loaded = load_asr(path, lang="ja", min_duration=0.05)
        expected = normalize_words(raw, "ja", 0.05)
        self.assertEqual(loaded["meta"]["unit_language"], "ja")
        self.assertEqual(loaded["words"], expected)

    def test_load_asr_without_text_keeps_external_words(self):
        words = [{"norm": "x", "type": "word", "start": 0.0, "end": 1.0}]
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "asr.json"
            save_asr(path, {"meta": {}, "words": words})
            loaded = load_asr(path, lang="en")
        self.assertEqual(loaded["words"], words)


if __name__ == "__main__":
    unittest.main()
