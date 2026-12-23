import hashlib
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from lyrics_sync import preprocess  # noqa: E402


class TestSha256(unittest.TestCase):
    def test_sha256_matches_hashlib_across_chunks(self):
        payload = b"lyrics-sync" * 1000
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "data.bin"
            path.write_bytes(payload)
            got = preprocess.sha256_file(path, chunk=7)
        self.assertEqual(got, hashlib.sha256(payload).hexdigest())


class TestToolDiscovery(unittest.TestCase):
    def test_env_dir_is_first_candidate(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(
                os.environ, {"LYRICS_SYNC_FFMPEG_DIR": td}, clear=False
            ):
                first = next(preprocess._candidates("ffmpeg"))
        exe = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
        self.assertEqual(first, pathlib.Path(td) / exe)

    def test_tool_found_and_missing(self):
        with tempfile.TemporaryDirectory() as td:
            fake = pathlib.Path(td) / "fakebin"
            fake.write_text("", encoding="utf-8")
            with mock.patch.object(preprocess, "_candidates", return_value=iter([fake])):
                self.assertEqual(preprocess._tool.__wrapped__("fakebin"), str(fake))
            with mock.patch.object(preprocess, "_candidates", return_value=iter([])):
                with self.assertRaises(RuntimeError) as ctx:
                    preprocess._tool.__wrapped__("no-such-tool")
                self.assertIn("未找到 no-such-tool", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
