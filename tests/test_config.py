import copy
import os
import pathlib
import re
import sys
import tempfile
import unittest
from unittest import mock

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lyrics_sync.config import (  # noqa: E402
    DEFAULTS,
    deep_merge,
    hf_snapshot_dir,
    load_config,
    model_cache_dir,
    resolve_device,
    resolve_local_model,
)


def flatten(data, prefix=""):
    out = {}
    for key, value in data.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            out.update(flatten(value, name))
        else:
            out[name] = value
    return out


class TestConfig(unittest.TestCase):
    def test_example_config_matches_defaults(self):
        """config.example.yaml 与内置 DEFAULTS 的键和默认值必须完全一致。"""
        example = yaml.safe_load((ROOT / "config.example.yaml").read_text(encoding="utf-8"))
        a, b = flatten(DEFAULTS), flatten(example)
        self.assertEqual(sorted(set(b) - set(a)), [], "样例多出未在 DEFAULTS 定义的键")
        self.assertEqual(sorted(set(a) - set(b)), [], "样例缺少 DEFAULTS 中的键")
        diffs = {k: (a[k], b[k]) for k in set(a) & set(b) if a[k] != b[k]}
        self.assertEqual(diffs, {})

    def test_deep_merge_keeps_untouched_nested_defaults(self):
        merged = deep_merge(DEFAULTS, {"align": {"min_sim": 0.8}, "lyrics": {"language": "ja"}})
        self.assertEqual(merged["align"]["min_sim"], 0.8)
        self.assertEqual(merged["align"]["gap_open"], DEFAULTS["align"]["gap_open"])
        self.assertEqual(merged["asr"]["model"], DEFAULTS["asr"]["model"])
        self.assertEqual(merged["lyrics"]["language"], "ja")
        self.assertNotEqual(merged["align"]["min_sim"], DEFAULTS["align"]["min_sim"])
        self.assertEqual(DEFAULTS["align"]["min_sim"], 0.6, "不得修改原 DEFAULTS")

    def test_deep_merge_replaces_lists_and_scalars(self):
        merged = deep_merge(
            {"lyrics": {"extra_marker_keywords": ["a", "b"]}, "asr": {"beam_size": 5}},
            {"lyrics": {"extra_marker_keywords": ["x"]}, "asr": {"beam_size": 2}},
        )
        self.assertEqual(merged["lyrics"]["extra_marker_keywords"], ["x"])
        self.assertEqual(merged["asr"]["beam_size"], 2)

    def test_load_config_normalizes_types_and_signs(self):
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "config.yaml"
            path.write_text(
                "align:\n  gap_open: 1.5\n  gap_extend: 0.2\n  min_sim: 0.7\n"
                "report:\n  weak_sim: 0.8\n  warn_weak_ratio: 0.5\n"
                "lyrics:\n  language: ja\n  drop_square_brackets: false\n"
                "custom_section:\n  keep: 1\n",
                encoding="utf-8",
            )
            cfg = load_config(str(path))
        self.assertEqual(cfg["align"]["gap_open"], -1.5)
        self.assertEqual(cfg["align"]["gap_extend"], -0.2)
        self.assertEqual(cfg["align"]["min_sim"], 0.7)
        self.assertEqual(cfg["report"]["weak_sim"], 0.8)
        self.assertEqual(cfg["report"]["warn_weak_ratio"], 0.5)
        self.assertEqual(cfg["lyrics"]["language"], "ja")
        self.assertFalse(cfg["lyrics"]["drop_square_brackets"])
        self.assertEqual(cfg["custom_section"]["keep"], 1)
        self.assertEqual(cfg["_config_path"], str(path))
        self.assertEqual(cfg["_shift"], 0.0)

    def test_load_config_missing_file_raises(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                load_config(str(pathlib.Path(td) / "nope.yaml"))

    def test_load_config_non_mapping_raises(self):
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "bad.yaml"
            path.write_text("- 1\n- 2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(str(path))

    def test_model_cache_dir_env_and_empty(self):
        cfg = copy.deepcopy(DEFAULTS)
        with mock.patch.dict(os.environ, {"LYRICS_SYNC_MODEL_DIR": ""}, clear=False):
            self.assertIsNone(model_cache_dir(cfg))
        with tempfile.TemporaryDirectory() as td:
            target = os.path.join(td, "models")
            with mock.patch.dict(os.environ, {"LYRICS_SYNC_MODEL_DIR": target}, clear=False):
                got = model_cache_dir(cfg)
            self.assertEqual(got, target)
            self.assertTrue(os.path.isdir(target))

    def test_model_cache_dir_relative_to_config_file(self):
        """配置文件里的相对路径以配置文件所在目录为基准，与当前工作目录无关。"""
        with tempfile.TemporaryDirectory() as td:
            base = pathlib.Path(td)
            cfg_path = base / "config.yaml"
            cfg_path.write_text("asr:\n  model_cache_dir: .cache/models\n", encoding="utf-8")
            cfg = load_config(str(cfg_path))
            other = base / "other"
            other.mkdir()
            old = os.getcwd()
            os.chdir(str(other))
            try:
                with mock.patch.dict(os.environ, {"LYRICS_SYNC_MODEL_DIR": ""}, clear=False):
                    got = model_cache_dir(cfg)
            finally:
                os.chdir(old)
            self.assertEqual(
                os.path.normcase(pathlib.Path(got).resolve()),
                os.path.normcase((base / ".cache" / "models").resolve()),
            )
            self.assertTrue(os.path.isdir(got))

    def test_model_cache_dir_relative_without_config_file_uses_project_root(self):
        """没有配置文件时，相对路径落在项目根目录下，而不是随 cwd 漂移。"""
        with tempfile.TemporaryDirectory() as td:
            cfg = copy.deepcopy(DEFAULTS)
            cfg["asr"]["model_cache_dir"] = ".cache/models"
            with mock.patch("lyrics_sync.config.PROJECT_ROOT", pathlib.Path(td)), \
                 mock.patch.dict(os.environ, {"LYRICS_SYNC_MODEL_DIR": ""}, clear=False):
                got = model_cache_dir(cfg)
            self.assertEqual(
                os.path.normcase(pathlib.Path(got).resolve()),
                os.path.normcase((pathlib.Path(td) / ".cache" / "models").resolve()),
            )
            self.assertTrue(os.path.isdir(got))

    def test_model_cache_dir_config_takes_precedence_over_env(self):
        """配置值优先于环境变量（所以只设环境变量不生效，必须改配置或留空）。"""
        with tempfile.TemporaryDirectory() as td:
            cfg = copy.deepcopy(DEFAULTS)
            cfg["asr"]["model_cache_dir"] = "from_cfg"
            with mock.patch.dict(
                os.environ, {"LYRICS_SYNC_MODEL_DIR": str(pathlib.Path(td) / "from_env")}, clear=False
            ), mock.patch("lyrics_sync.config.PROJECT_ROOT", pathlib.Path(td)):
                got = model_cache_dir(cfg)
            self.assertEqual(
                os.path.normcase(pathlib.Path(got).resolve()),
                os.path.normcase((pathlib.Path(td) / "from_cfg").resolve()),
            )

    def test_model_cache_dir_env_relative_to_cwd(self):
        """环境变量给的相对路径按当前工作目录解析。"""
        with tempfile.TemporaryDirectory() as td:
            cfg = copy.deepcopy(DEFAULTS)
            old = os.getcwd()
            os.chdir(td)
            try:
                with mock.patch.dict(os.environ, {"LYRICS_SYNC_MODEL_DIR": "models"}, clear=False):
                    got = model_cache_dir(cfg)
            finally:
                os.chdir(old)
            self.assertEqual(
                os.path.normcase(pathlib.Path(got).resolve()),
                os.path.normcase((pathlib.Path(td) / "models").resolve()),
            )
            self.assertTrue(os.path.isdir(got))

    def test_repo_yaml_configs_have_no_absolute_paths(self):
        """随仓库分发的 yaml 不得写死盘符绝对路径（其他开发者/换机器会失效）。"""
        pattern = re.compile(r"(^|[\s\"'])[A-Za-z]:[\\/]")
        paths = [ROOT / "config.example.yaml", *sorted((ROOT / "samples").glob("*.yaml"))]
        self.assertGreaterEqual(len(paths), 2)
        for path in paths:
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                code = line.split("#", 1)[0]
                self.assertIsNone(
                    pattern.search(code), f"{path.name}:{lineno} 含绝对路径：{line.strip()}"
                )

    def test_sample_beam1_cache_stays_inside_project(self):
        """样例配置的相对缓存路径解析到项目根 .cache/models（不是 samples/.cache）。"""
        cfg = load_config(str(ROOT / "samples" / "config_beam1.yaml"))
        with mock.patch.dict(os.environ, {"LYRICS_SYNC_MODEL_DIR": ""}, clear=False):
            got = pathlib.Path(model_cache_dir(cfg)).resolve()
        self.assertEqual(
            os.path.normcase(str(got)),
            os.path.normcase(str((ROOT / ".cache" / "models").resolve())),
        )
        self.assertEqual(cfg["asr"]["device"], "auto")
        self.assertEqual(cfg["asr"]["compute_type"], "auto")

    def test_hf_snapshot_dir_detects_complete_model(self):
        """HF 缓存结构完整时识别为已缓存；缺 model.bin 视为不完整。"""
        with tempfile.TemporaryDirectory() as td:
            cache = pathlib.Path(td)
            repo_dir = cache / "models--Systran--faster-whisper-large-v3"
            snap = repo_dir / "snapshots" / "rev1"
            snap.mkdir(parents=True)
            for name in ("config.json", "model.bin", "tokenizer.json", "preprocessor_config.json", "vocabulary.json"):
                (snap / name).write_text("x", encoding="utf-8")
            (repo_dir / "refs").mkdir()
            (repo_dir / "refs" / "main").write_text("rev1", encoding="utf-8")
            self.assertEqual(hf_snapshot_dir(cache, "large-v3"), snap)
            (snap / "model.bin").unlink()
            self.assertIsNone(hf_snapshot_dir(cache, "large-v3"))
            self.assertIsNone(hf_snapshot_dir(cache, "medium"))

    def test_resolve_local_model_dir_relative_to_config(self):
        """asr.model 指向平铺模型目录时解析为绝对路径（相对 config.yaml 所在目录）。"""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            model_dir = root / "faster-whisper-large-v3"
            model_dir.mkdir()
            (model_dir / "model.bin").write_text("x", encoding="utf-8")
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            cfg = copy.deepcopy(DEFAULTS)
            cfg["_config_path"] = str(root / "config.yaml")
            other = root / "other"
            other.mkdir()
            old = os.getcwd()
            os.chdir(str(other))
            try:
                got = resolve_local_model("faster-whisper-large-v3", cfg)
            finally:
                os.chdir(old)
            self.assertEqual(os.path.normcase(got), os.path.normcase(str(model_dir.resolve())))
            self.assertIsNone(resolve_local_model("large-v3", cfg))

    def test_resolve_device_auto(self):
        cfg = copy.deepcopy(DEFAULTS)
        with mock.patch("lyrics_sync.config.cuda_available", return_value=True):
            self.assertEqual(resolve_device(cfg), ("cuda", "float16"))
        with mock.patch("lyrics_sync.config.cuda_available", return_value=False):
            self.assertEqual(resolve_device(cfg), ("cpu", "int8"))
        cfg["asr"]["device"] = "cpu"
        cfg["asr"]["compute_type"] = "float16"
        with mock.patch("lyrics_sync.config.cuda_available", return_value=True):
            self.assertEqual(resolve_device(cfg), ("cpu", "float16"))


if __name__ == "__main__":
    unittest.main()
