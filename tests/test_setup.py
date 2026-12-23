import importlib.util
import pathlib
import tempfile
import unittest
import os
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("lyrics_sync_setup", ROOT / "scripts" / "setup.py")
setup = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(setup)  # type: ignore[union-attr]


def make_fake_venv(base: pathlib.Path, recorded: str) -> pathlib.Path:
    """在 base 下造一个带 activate 的假 venv，activate 里记录创建时的路径。"""
    venv = base / "venv"
    act_dir = venv / ("Scripts" if setup.IS_WIN else "bin")
    act_dir.mkdir(parents=True)
    (act_dir / "activate").write_text(f"VIRTUAL_ENV='{recorded}'\n", encoding="utf-8")
    return venv


class TestVenvStale(unittest.TestCase):
    def test_current_path_is_not_stale(self):
        with tempfile.TemporaryDirectory() as td:
            venv = make_fake_venv(pathlib.Path(td), str(pathlib.Path(td) / "venv"))
            self.assertFalse(setup.venv_is_stale(venv))

    def test_old_path_is_stale(self):
        """目录搬移后 activate 里还是旧路径，应判定为过期。"""
        with tempfile.TemporaryDirectory() as td:
            venv = make_fake_venv(pathlib.Path(td), "D:/old-place/lyrics-sync/.venv")
            self.assertTrue(setup.venv_is_stale(venv))

    def test_missing_activate_is_not_treated_as_stale(self):
        with tempfile.TemporaryDirectory() as td:
            venv = pathlib.Path(td) / "venv"
            venv.mkdir()
            self.assertFalse(setup.venv_is_stale(venv))

    def test_ensure_venv_rebuilds_stale_venv(self):
        """过期的 venv 会被删除重建（不直接复用带旧路径的入口）。"""
        with tempfile.TemporaryDirectory() as td:
            venv = make_fake_venv(pathlib.Path(td), "D:/old-place/lyrics-sync/.venv")
            py = setup.venv_python(venv)
            py.write_text("old", encoding="utf-8")

            def fake_run(cmd, env=None, check=True, quiet=False):
                self.assertFalse(py.exists(), "重建前应已删除旧 venv")
                act = venv / ("Scripts" if setup.IS_WIN else "bin") / "activate"
                act.parent.mkdir(parents=True, exist_ok=True)
                act.write_text(f"VIRTUAL_ENV='{venv}'\n", encoding="utf-8")
                py.write_text("new", encoding="utf-8")
                return 0

            with mock.patch.object(setup, "run", side_effect=fake_run):
                got = setup.ensure_venv(venv, force=False)
            self.assertEqual(got, py)
            self.assertEqual(py.read_text(encoding="utf-8"), "new")
            self.assertFalse(setup.venv_is_stale(venv))

    def test_ensure_venv_reuses_valid_venv(self):
        with tempfile.TemporaryDirectory() as td:
            venv = make_fake_venv(pathlib.Path(td), str(pathlib.Path(td) / "venv"))
            py = setup.venv_python(venv)
            py.write_text("ok", encoding="utf-8")
            with mock.patch.object(setup, "run", side_effect=AssertionError("不应重建")):
                got = setup.ensure_venv(venv, force=False)
            self.assertEqual(got, py)


def make_model_snapshot(cache: pathlib.Path, repo: str, rev: str = "rev1", complete: bool = True) -> pathlib.Path:
    repo_dir = cache / ("models--" + repo.replace("/", "--"))
    snap = repo_dir / "snapshots" / rev
    snap.mkdir(parents=True)
    files = ["config.json", "tokenizer.json", "preprocessor_config.json", "vocabulary.json"]
    if complete:
        files.append("model.bin")
    for name in files:
        (snap / name).write_text("x", encoding="utf-8")
    (repo_dir / "refs").mkdir()
    (repo_dir / "refs" / "main").write_text(rev, encoding="utf-8")
    return snap


class TestModelCache(unittest.TestCase):
    def test_local_model_snapshot_detects_complete_cache(self):
        with tempfile.TemporaryDirectory() as td:
            cache = pathlib.Path(td)
            snap = make_model_snapshot(cache, "Systran/faster-whisper-large-v3")
            self.assertEqual(
                setup.local_model_snapshot(cache, "Systran/faster-whisper-large-v3"), snap
            )
            self.assertIsNone(setup.local_model_snapshot(cache, "Systran/faster-whisper-medium"))

    def test_local_model_snapshot_rejects_incomplete_cache(self):
        """缺 model.bin（下载中断）时不算已缓存，避免误判为可用。"""
        with tempfile.TemporaryDirectory() as td:
            cache = pathlib.Path(td)
            make_model_snapshot(cache, "Systran/faster-whisper-large-v3", complete=False)
            self.assertIsNone(setup.local_model_snapshot(cache, "Systran/faster-whisper-large-v3"))

    def test_download_model_skips_when_cache_complete(self):
        """模型已就位时 --with-model 直接跳过，不调用下载（不碰网络）。"""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            make_model_snapshot(root / ".cache" / "models", "Systran/faster-whisper-large-v3")
            with mock.patch.object(setup, "ROOT", root), mock.patch.object(
                setup, "run", side_effect=AssertionError("不应触发下载")
            ):
                setup.download_model(root / "py", {}, "large-v3", mirror=False)

    def test_configured_model_cache_reads_relative_config(self):
        """setup.py 解析 config.yaml 里的相对 model_cache_dir（以配置文件目录为基准）。"""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "config.yaml").write_text(
                "asr:\n  model_cache_dir: \".cache/models\"  # 注释\n", encoding="utf-8"
            )
            with mock.patch.object(setup, "ROOT", root), mock.patch.dict(
                os.environ, {"LYRICS_SYNC_MODEL_DIR": ""}, clear=False
            ):
                got = setup.configured_model_cache()
            self.assertEqual(
                os.path.normcase(str(got)),
                os.path.normcase(str((root / ".cache" / "models").resolve())),
            )

    def test_configured_model_cache_falls_back_to_default(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            with mock.patch.object(setup, "ROOT", root), mock.patch.dict(
                os.environ, {"LYRICS_SYNC_MODEL_DIR": ""}, clear=False
            ):
                got = setup.configured_model_cache()
            self.assertEqual(
                os.path.normcase(str(got)),
                os.path.normcase(str((root / ".cache" / "models").resolve())),
            )


if __name__ == "__main__":
    unittest.main()
