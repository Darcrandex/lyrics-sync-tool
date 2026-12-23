"""① 预处理：ffmpeg 解码为 16kHz 单声道 WAV、探测时长、可选人声分离。"""

from __future__ import annotations

import glob
import hashlib
import os
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Iterator


def _candidates(name: str) -> Iterator[Path]:
    """ffmpeg/ffprobe 的候选位置：环境变量 → PATH → Windows 常见安装位置。"""
    exe = f"{name}.exe" if os.name == "nt" else name

    env_dir = os.environ.get("LYRICS_SYNC_FFMPEG_DIR")
    if env_dir:
        yield Path(env_dir) / exe

    found = shutil.which(name)
    if found:
        yield Path(found)

    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA", "")
        if local:
            # winget 安装：命令别名 shim + 包目录
            yield Path(local) / "Microsoft" / "WinGet" / "Links" / exe
            pattern = str(
                Path(local) / "Microsoft" / "WinGet" / "Packages" / "Gyan.FFmpeg*"
                / "**" / "bin" / exe
            )
            for p in sorted(glob.glob(pattern, recursive=True)):
                yield Path(p)
        for fixed in (r"C:\ffmpeg\bin", r"C:\Program Files\ffmpeg\bin"):
            yield Path(fixed) / exe


@lru_cache(maxsize=None)
def _tool(name: str) -> str:
    for cand in _candidates(name):
        if cand.is_file():
            return str(cand)
    raise RuntimeError(
        f"未找到 {name}。请先安装 ffmpeg 并把它加入 PATH"
        f"（Windows: winget install Gyan.FFmpeg；Ubuntu: sudo apt install -y ffmpeg；"
        f"macOS: brew install ffmpeg），或用环境变量 LYRICS_SYNC_FFMPEG_DIR 指向其 bin 目录"
    )


def ensure_ffmpeg() -> str:
    """确认 ffmpeg / ffprobe 可用，返回版本首行。"""
    out = subprocess.run(
        [_tool("ffmpeg"), "-version"], capture_output=True, text=True, check=True
    ).stdout
    _tool("ffprobe")
    return out.splitlines()[0] if out else "ffmpeg"


def probe_duration(path: str | Path) -> float:
    """音频总时长（秒）。"""
    out = subprocess.run(
        [
            _tool("ffprobe"), "-v", "error",
            "-show_entries", "format=duration",
            "-of", "csv=p=0",
            str(path),
        ],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    ).stdout.strip()
    try:
        return float(out)
    except ValueError as exc:  # pragma: no cover
        raise RuntimeError(f"无法解析音频时长: {path} (ffprobe 输出: {out!r})") from exc


def to_wav16k(src: str | Path, dst: str | Path) -> Path:
    """统一转成 16kHz 单声道 16bit PCM（Whisper 系列的标准输入）。"""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            _tool("ffmpeg"), "-y", "-v", "error",
            "-i", str(src),
            "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            str(dst),
        ],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return dst


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    """音频文件哈希，用于 --resume 判断识别结果是否可复用。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def separate_vocals(src: str | Path, outdir: str | Path, model: str = "htdemucs") -> Path:
    """可选：用 Demucs 分离人声，返回 vocals.wav 路径（时长不变，时间可直接用）。"""
    try:
        import demucs  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("未安装 demucs，无法使用 --separate-vocals（pip install demucs）") from exc

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable, "-m", "demucs",
            "--two-stems=vocals", "-n", model,
            "-o", str(outdir), str(src),
        ],
        check=True,
    )
    cand = outdir / model / Path(src).stem / "vocals.wav"
    if not cand.is_file():
        raise RuntimeError(f"人声分离完成但未找到输出文件: {cand}")
    return cand
