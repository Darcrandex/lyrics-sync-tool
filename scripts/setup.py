#!/usr/bin/env python3
"""lyrics-sync 项目初始化脚本（跨平台，仅依赖 Python 标准库）。

克隆仓库后运行一次即可得到可用的开发环境：

    python scripts/setup.py                 # 建 venv、装依赖、检测 GPU/ffmpeg、跑单测
    python scripts/setup.py --with-model    # 顺便预下载 Whisper 模型（约 3.1 GB）
    python scripts/setup.py --mirror        # 国内网络：用 HF 镜像下载模型
    python scripts/setup.py --cpu           # 强制不装 CUDA 运行库
    python scripts/setup.py --check         # 只体检，不安装任何东西

脚本是幂等的：已存在的 venv / config.yaml 不会被覆盖，依赖已满足时 pip 会直接跳过。
本机相关的文件（.venv/、.cache/、config.yaml、input/）都已在 .gitignore 中，不会被提交。
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MIN_PYTHON = (3, 10)
IS_WIN = os.name == "nt"

# faster-whisper 模型名 → HuggingFace 仓库（预下载用；其余名字按 Systran 惯例拼接）
MODEL_REPOS = {
    "large-v3": "Systran/faster-whisper-large-v3",
    "large-v3-turbo": "Systran/faster-whisper-large-v3-turbo",
    "large-v2": "Systran/faster-whisper-large-v2",
    "medium": "Systran/faster-whisper-medium",
    "small": "Systran/faster-whisper-small",
    "base": "Systran/faster-whisper-base",
    "tiny": "Systran/faster-whisper-tiny",
}
MODEL_FILES = ["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary*"]

_failures: list[str] = []
_warnings: list[str] = []


# ------------------------------------------------------------------ 输出 helpers
def info(msg: str) -> None:
    print(f"[setup] {msg}", flush=True)


def ok(msg: str) -> None:
    print(f"[  ok  ] {msg}", flush=True)


def warn(msg: str) -> None:
    print(f"[ warn ] {msg}", flush=True)
    _warnings.append(msg)


def fail(msg: str) -> None:
    print(f"[ FAIL ] {msg}", file=sys.stderr, flush=True)
    _failures.append(msg)


def step(title: str) -> None:
    print(f"\n=== {title} ===", flush=True)


# ------------------------------------------------------------------ 基础工具
def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if IS_WIN else "bin/python")


def venv_bin(venv: Path, name: str) -> Path:
    if IS_WIN:
        return venv / "Scripts" / f"{name}.exe"
    return venv / "bin" / name


def build_env(venv: Path) -> dict:
    """子进程环境：把 pip 缓存与临时目录放进项目 .cache，避免撑爆系统盘。

    注意：**不**注入 PYTHONPATH —— 否则「包是否真的装进 venv」会被 src/ 兜住而看不出来，
    单元测试也可能在本该失败的情况下通过。
    """
    env = dict(os.environ)
    cache = ROOT / ".cache"
    (cache / "pip").mkdir(parents=True, exist_ok=True)
    (cache / "tmp").mkdir(parents=True, exist_ok=True)
    env.setdefault("PIP_CACHE_DIR", str(cache / "pip"))
    if IS_WIN:
        env["TMP"] = str(cache / "tmp")
        env["TEMP"] = str(cache / "tmp")
    env.pop("PYTHONPATH", None)
    return env


def run(cmd: list[str], env: dict | None = None, check: bool = True, quiet: bool = False) -> int:
    """运行命令；返回退出码。check=False 时失败不抛异常。"""
    if not quiet:
        print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    proc = subprocess.run([str(c) for c in cmd], cwd=str(ROOT), env=env)
    if check and proc.returncode != 0:
        raise RuntimeError(f"命令失败（exit {proc.returncode}）：{' '.join(str(c) for c in cmd)}")
    return proc.returncode


def capture(cmd: list[str], env: dict | None = None) -> str:
    try:
        out = subprocess.run(
            [str(c) for c in cmd], cwd=str(ROOT), env=env,
            capture_output=True, text=True, timeout=60,
        )
        return (out.stdout or "") + (out.stderr or "")
    except Exception:
        return ""


# ------------------------------------------------------------------ 各步骤
def check_python() -> bool:
    step("1/8 检查 Python")
    ver = sys.version_info
    info(f"解释器：{sys.executable}")
    info(f"版本：{ver.major}.{ver.minor}.{ver.micro}（{platform.system()} {platform.machine()}）")
    if (ver.major, ver.minor) < MIN_PYTHON:
        fail(f"需要 Python >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]}，当前 {ver.major}.{ver.minor}")
        return False
    if (ver.major, ver.minor) >= (3, 13):
        ok("版本满足要求（3.13 实测全部依赖都有预编译 wheel，无需源码编译）")
    else:
        ok("版本满足要求")
    return True


def venv_is_stale(venv: Path) -> bool:
    """虚拟环境记录的路径是否已过时（整目录搬移后旧 venv 不能直接复用）。

    venv 的 activate 脚本里写着创建时的绝对路径；目录被移动过后该路径不再匹配，
    此时解释器虽还能启动，但激活脚本、控制台入口（lyrics-sync.exe）与可编辑安装
    的 .pth 都指向旧位置，必须重建。
    """
    act = venv / ("Scripts/activate" if IS_WIN else "bin/activate")
    if not act.is_file():
        return False
    text = act.read_text(encoding="utf-8", errors="ignore").replace("\\", "/").lower()
    return str(venv).replace("\\", "/").lower() not in text


def ensure_venv(venv: Path, force: bool) -> Path | None:
    step("2/8 虚拟环境")
    py = venv_python(venv)
    stale = py.exists() and venv_is_stale(venv)
    if py.exists() and not force and not stale:
        ok(f"复用已有虚拟环境：{venv}")
        return py
    if (force or stale) and venv.exists():
        if stale:
            info(f"检测到虚拟环境来自其他路径（项目目录被移动过），自动重建：{venv}")
        else:
            info(f"--force：删除旧虚拟环境 {venv}")
        try:
            shutil.rmtree(venv)
        except OSError as exc:
            fail(f"删除旧虚拟环境失败：{exc}（是否仍有进程占用？关闭后重试或手动删除 {venv}）")
            return None
    info(f"创建虚拟环境：{venv}")
    try:
        run([sys.executable, "-m", "venv", str(venv)])
    except RuntimeError as exc:
        fail(f"创建虚拟环境失败：{exc}")
        return None
    if not py.exists():
        fail(f"虚拟环境创建后找不到解释器：{py}")
        return None
    ok("虚拟环境就绪")
    return py


def editable_installed(py: Path, env: dict) -> bool:
    """当前 venv 是否已把**本仓库**的 src/ 以可编辑方式安装。

    只看 site-packages 里的 dist-info + direct_url.json，**不能**靠 `import lyrics_sync` 判断：
    子进程环境里带 PYTHONPATH=src 时，未安装也会 import 成功，会误判成已安装。
    """
    code = (
        "import json, pathlib, sys\n"
        "root = sys.argv[1].lower()\n"
        "for d in sys.path:\n"
        "    if 'site-packages' not in d:\n"
        "        continue\n"
        "    for info in pathlib.Path(d).glob('lyrics_sync-*.dist-info'):\n"
        "        du = info / 'direct_url.json'\n"
        "        if not du.is_file():\n"
        "            continue\n"
        "        try:\n"
        "            url = json.loads(du.read_text(encoding='utf-8')).get('url', '').lower()\n"
        "        except Exception:\n"
        "            continue\n"
        "        if root in url:\n"
        "            print('YES')\n"
        "            raise SystemExit(0)\n"
        "print('NO')\n"
    )
    root = str(ROOT).replace("\\", "/").lower()
    return "YES" in capture([py, "-c", code, root], env=env)


def install_deps(py: Path, env: dict, dev: bool, force: bool) -> bool:
    step("3/8 安装 Python 依赖")
    if dev:
        info("测试仅用标准库 unittest，无额外开发依赖；--dev 保留兼容")
    try:
        run([py, "-m", "pip", "install", "--upgrade", "pip"], env=env)
        run([py, "-m", "pip", "install", "-r", "requirements.txt"], env=env)
        if editable_installed(py, env) and not force:
            info("lyrics-sync 已按可编辑模式安装在本仓库 src/ 下，跳过重复安装（--force 可强制重装）")
        else:
            run([py, "-m", "pip", "install", "-e", "."], env=env)
    except RuntimeError as exc:
        fail(f"依赖安装失败：{exc}")
        return False
    ok("核心依赖与 lyrics-sync 命令已安装")
    return True


def verify_install(py: Path, venv: Path, env: dict) -> bool:
    """确认包与命令行入口都真的装进了 venv（不靠 PYTHONPATH 兜底）。"""
    out = capture([py, "-c", "import lyrics_sync; print('IMPORT_OK', lyrics_sync.__version__)"], env=env)
    if "IMPORT_OK" not in out:
        fail(f"虚拟环境里 import lyrics_sync 失败：{out.strip()[:300]}")
        return False
    cli = venv_bin(venv, "lyrics-sync")
    if cli.exists():
        ver = capture([cli, "--version"], env=env).strip()
        ok(f"命令行入口可用：{ver or cli.name}")
    else:
        warn(f"未找到命令行入口 {cli}（可用 python -m lyrics_sync 代替）")
    return True


def has_nvidia_gpu() -> bool:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False
    return "NVIDIA" in capture([exe, "--query-gpu=name", "--format=csv,noheader"]).upper()


def install_cuda_libs(py: Path, env: dict, mode: str) -> None:
    step("4/8 GPU / CUDA 运行库")
    if mode == "cpu":
        info("--cpu：跳过 CUDA 运行库（将使用 CPU + int8，功能不受影响，只是慢）")
        return
    gpu = has_nvidia_gpu()
    if not gpu:
        if mode == "gpu":
            warn("未检测到 NVIDIA GPU（nvidia-smi 不可用），跳过 CUDA 运行库")
        else:
            info("未检测到 NVIDIA GPU：跳过 CUDA 运行库，运行时自动使用 CPU + int8")
        return
    name = capture([shutil.which("nvidia-smi"), "--query-gpu=name", "--format=csv,noheader"]).strip().splitlines()
    ok(f"检测到 GPU：{name[0] if name else 'NVIDIA'}")
    try:
        run([py, "-m", "pip", "install", "nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.*"], env=env)
        ok("cuBLAS / cuDNN 9 已安装（代码会自动把 DLL 目录加入搜索路径，无需手工改 PATH）")
    except RuntimeError as exc:
        warn(f"CUDA 运行库安装失败，可改用 CPU：{exc}")


def find_ffmpeg(name: str) -> Path | None:
    """与 src/lyrics_sync/preprocess.py 一致的发现顺序：环境变量 → PATH → Windows 常见位置。"""
    exe = f"{name}.exe" if IS_WIN else name
    env_dir = os.environ.get("LYRICS_SYNC_FFMPEG_DIR")
    if env_dir and (Path(env_dir) / exe).is_file():
        return Path(env_dir) / exe
    found = shutil.which(name)
    if found:
        return Path(found)
    if IS_WIN:
        import glob

        local = os.environ.get("LOCALAPPDATA", "")
        if local:
            link = Path(local) / "Microsoft" / "WinGet" / "Links" / exe
            if link.is_file():
                return link
            pattern = str(Path(local) / "Microsoft" / "WinGet" / "Packages" / "Gyan.FFmpeg*"
                          / "**" / "bin" / exe)
            for p in sorted(glob.glob(pattern, recursive=True)):
                return Path(p)
        for fixed in (r"C:\ffmpeg\bin", r"C:\Program Files\ffmpeg\bin"):
            if (Path(fixed) / exe).is_file():
                return Path(fixed) / exe
    return None


def check_ffmpeg(install: bool) -> None:
    step("5/8 ffmpeg / ffprobe")
    ffmpeg, ffprobe = find_ffmpeg("ffmpeg"), find_ffmpeg("ffprobe")
    if ffmpeg and ffprobe:
        ver = capture([ffmpeg, "-version"]).splitlines()
        ok(f"已就绪：{ver[0] if ver else 'ffmpeg'}")
        if not shutil.which("ffmpeg"):
            info(f"不在 PATH 中，但项目会自动发现：{ffmpeg.parent}")
            info("（也可设环境变量 LYRICS_SYNC_FFMPEG_DIR 指向该目录）")
        return
    if install:
        info("--install-ffmpeg：尝试自动安装（可能需要管理员权限）")
        if IS_WIN:
            cmd = ["winget", "install", "--id", "Gyan.FFmpeg", "-e", "--accept-package-agreements",
                   "--accept-source-agreements", "--silent"]
        elif platform.system() == "Darwin":
            cmd = ["brew", "install", "ffmpeg"]
        else:
            cmd = ["sudo", "apt-get", "install", "-y", "ffmpeg"]
        if shutil.which(cmd[0]) is None:
            warn(f"找不到 {cmd[0]}，请手动安装 ffmpeg")
            return
        if run(cmd, check=False) == 0:
            ok("ffmpeg 安装完成（Windows 需重开终端，或设置 LYRICS_SYNC_FFMPEG_DIR）")
        else:
            warn("自动安装失败，请按下方提示手动安装")
        return
    warn("未找到 ffmpeg / ffprobe —— 这是必需项，请安装后重跑本脚本：")
    print("        Windows : winget install Gyan.FFmpeg")
    print("        Ubuntu  : sudo apt update && sudo apt install -y ffmpeg")
    print("        macOS   : brew install ffmpeg")
    print("        或用 --install-ffmpeg 让脚本尝试自动安装；装完重开终端")


_MODEL_FILES_REQUIRED = ("config.json", "model.bin", "tokenizer.json", "preprocessor_config.json")


def configured_model_cache() -> Path:
    """模型缓存目录：读 config.yaml 的 asr.model_cache_dir（简单行解析，不依赖 PyYAML）；
    未配置时依次用环境变量 LYRICS_SYNC_MODEL_DIR、项目内 .cache/models。相对路径以 config.yaml 所在目录为基准。
    """
    default = ROOT / ".cache" / "models"
    cfg = ROOT / "config.yaml"
    raw = ""
    if cfg.is_file():
        try:
            for line in cfg.read_text(encoding="utf-8", errors="ignore").splitlines():
                code = line.split("#", 1)[0]
                m = re.match(r"\s*model_cache_dir\s*:\s*(.+?)\s*$", code)
                if m:
                    raw = m.group(1).strip().strip("\"'")
                    break
        except OSError:
            raw = ""
    if not raw:
        raw = os.environ.get("LYRICS_SYNC_MODEL_DIR", "").strip()
    if not raw:
        return default
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = (cfg.parent if cfg.is_file() else ROOT) / p
    return p.resolve()


def local_model_snapshot(cache: Path, repo: str) -> Path | None:
    """在 HF 缓存结构（models--<owner>--<repo>/snapshots/<rev>/）里查找完整模型；只查本地文件，不联网。"""
    repo_dir = cache / ("models--" + repo.replace("/", "--"))
    snaps = repo_dir / "snapshots"
    if not snaps.is_dir():
        return None
    cands: list[Path] = []
    ref = repo_dir / "refs" / "main"
    if ref.is_file():
        try:
            rev = ref.read_text(encoding="utf-8").strip()
        except OSError:
            rev = ""
        if rev:
            cands.append(snaps / rev)
    try:
        cands.extend(sorted((p for p in snaps.iterdir() if p.is_dir()),
                            key=lambda p: p.stat().st_mtime, reverse=True))
    except OSError:
        pass
    for snap in cands:
        if not snap.is_dir():
            continue
        if not all((snap / n).is_file() and (snap / n).stat().st_size > 0 for n in _MODEL_FILES_REQUIRED):
            continue
        if any((snap / n).is_file() and (snap / n).stat().st_size > 0
               for n in ("vocabulary.json", "vocabulary.txt")):
            return snap
    return None


def write_local_config() -> None:
    step("6/8 本机配置 config.yaml")
    cfg = ROOT / "config.yaml"
    if cfg.exists():
        ok(f"已存在，保持不变：{cfg}")
        return
    cfg.write_text(
        "# 由 scripts/setup.py 生成的本机配置（已在 .gitignore 中，不会提交）\n"
        "# 完整可调项见 config.example.yaml；命令行参数优先级更高。\n"
        "asr:\n"
        "  device: auto            # auto = 有 CUDA 用 CUDA，否则 CPU\n"
        "  compute_type: auto      # auto = cuda→float16 / cpu→int8\n"
        "  language: auto          # auto = 交给 Whisper 检测；建议命令行显式传 --lang ja/en/zh\n"
        '  model_cache_dir: ".cache/models"   # 相对本文件所在目录；模型缓存随项目走，避免撑爆系统盘\n'
        "lyrics:\n"
        "  language: auto          # auto = 按歌词文本判定单元语种\n",
        encoding="utf-8",
    )
    ok(f"已生成：{cfg}")


def ensure_dirs() -> None:
    step("7/8 工作目录")
    for name in ("input", "output"):
        d = ROOT / name
        d.mkdir(exist_ok=True)
        keep = d / ".gitkeep"
        if name == "input" and not keep.exists():
            keep.write_text("", encoding="utf-8")
    ok("input/ 与 output/ 就绪（把音频与同名 .txt 歌词放进 input/）")


def download_model(py: Path, env: dict, model: str, mirror: bool, retries: int = 4) -> None:
    step("8/8 预下载 Whisper 模型")
    repo = MODEL_REPOS.get(model, f"Systran/faster-whisper-{model}")
    cache = configured_model_cache()
    existing = local_model_snapshot(cache, repo)
    if existing:
        ok(f"检测到本地模型，跳过下载：{existing}")
        return
    cache.mkdir(parents=True, exist_ok=True)
    if mirror:
        env = dict(env)
        env["HF_ENDPOINT"] = "https://hf-mirror.com"
        info("使用 HF 镜像：https://hf-mirror.com")
    code = (
        "import sys\n"
        "from huggingface_hub import snapshot_download\n"
        "p = snapshot_download(sys.argv[1], cache_dir=sys.argv[2], allow_patterns=sys.argv[3].split(','))\n"
        "print('MODEL_AT', p)\n"
    )
    for attempt in range(1, retries + 1):
        info(f"下载 {repo} → {cache}（第 {attempt}/{retries} 次，约 3.1 GB，支持断点续传）")
        if run([py, "-c", code, repo, str(cache), ",".join(MODEL_FILES)], env=env, check=False) == 0:
            ok(f"模型就绪：{repo}")
            return
        if attempt < retries:
            wait = 30 * attempt
            warn(f"下载失败（常见原因是镜像限流 429），{wait}s 后重试")
            time.sleep(wait)
    warn("模型下载未成功；首次运行 lyrics-sync 时会自动重试下载")


def run_tests(py: Path, env: dict) -> None:
    step("验证：单元测试")
    if run([py, "-m", "unittest", "discover", "-s", "tests"], env=env, check=False) == 0:
        ok("单元测试全部通过")
    else:
        warn("单元测试未全部通过，请检查上方输出")


def self_check(py: Path | None, model: str = "large-v3") -> int:
    """--check：只体检，不安装。"""
    step("环境体检（不安装任何东西）")
    info(f"项目根目录：{ROOT}")
    if py is None:
        py = venv_python(ROOT / ".venv")
    if not py.exists():
        fail(f"找不到虚拟环境：{py}（先运行 python scripts/setup.py）")
        return 1
    ok(f"虚拟环境：{py}")
    env = build_env(py.parent.parent)
    out = capture([py, "-c", "import lyrics_sync; print('IMPORT_OK', lyrics_sync.__version__)"], env=env)
    if "IMPORT_OK" in out:
        ok(f"lyrics_sync 可导入：{out.strip().splitlines()[0]}")
    else:
        fail("虚拟环境里 import lyrics_sync 失败（先运行 python scripts/setup.py）")
    report = capture([py, "-c", "import importlib.metadata as m;"
                             "print('faster-whisper', m.version('faster-whisper'));"
                             "print('ctranslate2', m.version('ctranslate2'));"
                             "print('rapidfuzz', m.version('rapidfuzz'));"
                             "print('pypinyin', m.version('pypinyin'));"
                             "print('pykakasi', m.version('pykakasi'))"])
    for line in report.strip().splitlines():
        ok(f"依赖 {line}")
    cuda = run(
        [py, "-c", "import ctranslate2,sys; sys.exit(0 if ctranslate2.get_cuda_device_count()>0 else 1)"],
        check=False, quiet=True,
    )
    if cuda == 0:
        ok("CUDA 设备：可用")
    else:
        info("CUDA 设备：不可用（将使用 CPU + int8）")
    ff = find_ffmpeg("ffmpeg")
    if ff and find_ffmpeg("ffprobe"):
        ok(f"ffmpeg / ffprobe：已就绪（{ff}）")
    else:
        warn("ffmpeg / ffprobe：未找到（必需项）")
    if (ROOT / "config.yaml").exists():
        ok("config.yaml：已存在")
    else:
        info("config.yaml：不存在（将使用内置默认值；运行 setup.py 可生成）")
    cache = configured_model_cache()
    repo = MODEL_REPOS.get(model, f"Systran/faster-whisper-{model}")
    snap = local_model_snapshot(cache, repo)
    if snap:
        ok(f"Whisper 模型 {model}：已缓存（{snap}）")
    else:
        info(f"Whisper 模型 {model}：未缓存（首次运行会下载，或 --with-model 预下载）")
    run_tests(py, env)
    print_summary()
    return 1 if _failures else 0


def print_summary() -> None:
    print("\n" + "=" * 60)
    if _failures:
        print(f"完成，但有 {len(_failures)} 项失败：")
        for f in _failures:
            print(f"  - {f}")
    else:
        print("环境就绪 ✅")
    if _warnings:
        print(f"注意事项（{len(_warnings)}）：")
        for w in _warnings:
            print(f"  - {w}")
    if not _failures:
        act = r".venv\Scripts\Activate.ps1" if IS_WIN else "source .venv/bin/activate"
        print("\n下一步：")
        print(f"  1. 激活环境：{act}")
        print("  2. 跑一首日语歌：")
        print('     lyrics-sync run --audio "input/xxx.mp3" --lyrics "input/xxx.txt" \\')
        print("                     --outdir output/xxx --lang ja --title xxx")
        print("  3. 调参/平移时间用 realign（复用识别结果，秒级）：")
        print("     lyrics-sync realign --asr output/xxx/debug/asr_words.json \\")
        print("                         --lyrics input/xxx.txt --outdir output/xxx --lang ja --shift 0.12")
        print("  4. 提交前：python -m unittest discover -s tests")
        print("\n提示：务必显式传 --lang（ja / en / zh），自动检测对歌声容易误判。")
    print("=" * 60, flush=True)


# ------------------------------------------------------------------ 入口
def main() -> int:
    ap = argparse.ArgumentParser(
        description="lyrics-sync 项目初始化：建 venv、装依赖、检测 GPU/ffmpeg、生成 config.yaml、跑单测",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--venv", default=".venv", help="虚拟环境目录（默认 .venv）")
    ap.add_argument("--cpu", action="store_true", help="不安装 CUDA 运行库，强制 CPU")
    ap.add_argument("--gpu", action="store_true", help="检测不到 GPU 时也提示（默认静默跳过）")
    ap.add_argument("--dev", action="store_true", help="兼容旧参数（测试仅用标准库 unittest，无额外依赖）")
    ap.add_argument("--with-model", action="store_true", help="预下载 Whisper 模型（约 3.1 GB）")
    ap.add_argument("--model", default="large-v3", help="预下载的模型名（默认 large-v3）")
    ap.add_argument("--mirror", action="store_true", help="用 HF 镜像（hf-mirror.com）下载模型")
    ap.add_argument("--install-ffmpeg", action="store_true", help="尝试自动安装 ffmpeg（可能需要管理员权限）")
    ap.add_argument("--skip-tests", action="store_true", help="安装后不跑单元测试")
    ap.add_argument("--force", action="store_true", help="删除并重建已有虚拟环境")
    ap.add_argument("--check", action="store_true", help="只体检，不安装任何东西")
    args = ap.parse_args()

    if args.cpu and args.gpu:
        ap.error("--cpu 与 --gpu 不能同时使用")

    venv = (ROOT / args.venv).resolve()

    if args.check:
        return self_check(venv_python(venv), args.model)

    print("lyrics-sync 环境初始化")
    print(f"项目根目录：{ROOT}")
    print(f"平台：{platform.system()} {platform.release()} / Python {platform.python_version()}")

    if not check_python():
        print_summary()
        return 1

    py = ensure_venv(venv, args.force)
    if py is None:
        print_summary()
        return 1

    env = build_env(venv)

    if not install_deps(py, env, args.dev, args.force):
        print_summary()
        return 1

    if not verify_install(py, venv, env):
        print_summary()
        return 1

    install_cuda_libs(py, env, "cpu" if args.cpu else ("gpu" if args.gpu else "auto"))
    check_ffmpeg(args.install_ffmpeg)
    write_local_config()
    ensure_dirs()

    if args.with_model:
        download_model(py, env, args.model, args.mirror)
    else:
        step("8/8 预下载 Whisper 模型")
        repo = MODEL_REPOS.get(args.model, f"Systran/faster-whisper-{args.model}")
        existing = local_model_snapshot(configured_model_cache(), repo)
        if existing:
            ok(f"检测到本地模型，首次运行不会重复下载：{existing}")
        else:
            info("未检测到本地模型（首次运行会自动下载约 3.1 GB；想现在就下可加 --with-model，国内网络建议加 --mirror）")

    if not args.skip_tests:
        run_tests(py, env)

    print_summary()
    return 1 if _failures else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[setup] 已中断", file=sys.stderr)
        sys.exit(130)
