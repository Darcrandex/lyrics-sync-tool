"""配置加载：内置默认值 → config.yaml 覆盖 → 命令行参数覆盖。"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

from .lang import normalize_lang

DEFAULTS: Dict[str, Any] = {
    "asr": {
        "engine": "faster-whisper",
        "model": "large-v3",
        "language": "zh",
        "device": "auto",            # auto | cuda | cpu
        "compute_type": "auto",      # auto | float16 | int8_float16 | int8
        "beam_size": 5,
        "temperature": 0.0,
        "condition_on_previous_text": False,
        "vad_filter": False,
        "initial_prompt_max_chars": 200,
        "min_word_duration": 0.02,   # 词时长低于此值视为时间戳塌缩（degenerate）
        "model_cache_dir": "",       # 空 = HF 默认缓存；也可用环境变量 LYRICS_SYNC_MODEL_DIR
    },
    "align": {
        "min_sim": 0.6,
        "match_gain": 2.0,
        "gap_open": -1.0,
        "gap_extend": -0.3,
        "prob_weight_floor": 0.5,
        "degenerate_weight": 0.25,  # 时间戳塌缩（时长≈0）的识别词权重折减，避免抢走正常副本的锚点
        "han_exact_sim": 1.0,
        "han_pinyin_sim": 0.9,
        "pinyin_fuzzy_scale": 0.8,
        "reading_exact_sim": 0.9,   # 日语读音相同（恋/こい）
        "reading_candidate_sim": 0.85,  # 日语多读音候选命中（歌词 きみ ↔ 识别 君）
        "reading_prefix_sim": 0.7,  # 日语读音前缀包含（心/こ，汉字被拆成假名时）
        "word_stem_sim": 0.9,       # 英文词形等价（walk/walking、seven/7）
        "word_sim_threshold": 0.75,
    },
    "timeline": {
        "line_min_gap": 0.25,
        "tail_max": 0.35,
        "tail_ratio": 0.4,
        "last_tail_max": 1.0,
        "min_char_gap": 0.06,
    },
    "report": {
        "warn_ratio": 0.6,
        "check_ratio": 0.3,
        "warn_sim": 0.7,
        "check_sim": 0.5,
        "weak_sim": 0.75,            # sim 低于此值的锚点算“弱锚点”
        "low_prob": 0.5,             # prob 低于此值的锚点算“低置信锚点”
        "warn_weak_ratio": 0.4,      # 弱锚点占锚点的比例 ≥ 此值 → WARN
        "check_weak_ratio": 0.6,     # 弱锚点占比 ≥ 此值 → CHECK
        "warn_low_prob_ratio": 0.3,  # 低置信锚点占比 ≥ 此值 → WARN
        "check_low_prob_ratio": 0.5, # 低置信锚点占比 ≥ 此值 → CHECK
    },
    "output": {"enhanced": True, "srt": True, "vtt": False, "by": "lyrics-sync"},
    "lyrics": {
        "extra_marker_keywords": [],
        "drop_unknown_markers": False,
        "drop_square_brackets": True,   # 中括号 [] / ［］ 内容一律删除（给 AI 的制作说明）
        "keep_blank_lines": True,       # 保留歌词原文的空行作为分段标记（写入 LRC / 增强 LRC）
        "language": "",   # 空 = 跟随 asr.language；auto = 按歌词文本自动判断
    },
}

# 项目根目录（src/lyrics_sync/config.py → 上两级）
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """递归合并；override 里的标量/列表整体覆盖 base。"""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    """读取配置。未指定 path 时依次尝试 ./config.yaml、项目根 config.yaml。"""
    cfg = copy.deepcopy(DEFAULTS)
    used: Optional[Path] = None

    if path:
        used = Path(path)
        if not used.is_file():
            raise FileNotFoundError(f"配置文件不存在: {used}")
    else:
        for cand in (Path.cwd() / "config.yaml", PROJECT_ROOT / "config.yaml"):
            if cand.is_file():
                used = cand
                break

    if used is not None:
        data = yaml.safe_load(used.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError(f"配置文件格式错误（顶层应为映射）: {used}")
        cfg = deep_merge(cfg, data)

    cfg["_config_path"] = str(used) if used else None
    _normalize(cfg)
    return cfg


def _normalize(cfg: Dict[str, Any]) -> None:
    """类型收敛与符号约定：空位罚分一律为负数。"""
    a = cfg["align"]
    for key in ("min_sim", "match_gain", "prob_weight_floor", "degenerate_weight", "han_exact_sim",
                "han_pinyin_sim", "pinyin_fuzzy_scale", "reading_exact_sim",
                "reading_candidate_sim", "reading_prefix_sim", "word_stem_sim",
                "word_sim_threshold"):
        a[key] = float(a[key])
    a["gap_open"] = -abs(float(a["gap_open"]))
    a["gap_extend"] = -abs(float(a["gap_extend"]))

    t = cfg["timeline"]
    for key in ("line_min_gap", "tail_max", "tail_ratio", "last_tail_max", "min_char_gap"):
        t[key] = float(t[key])

    r = cfg["report"]
    for key in ("warn_ratio", "check_ratio", "warn_sim", "check_sim",
                "weak_sim", "low_prob", "warn_weak_ratio", "check_weak_ratio",
                "warn_low_prob_ratio", "check_low_prob_ratio"):
        r[key] = float(r[key])

    s = cfg["asr"]
    s["language"] = normalize_lang(s.get("language"))
    s["beam_size"] = int(s["beam_size"])
    s["temperature"] = float(s["temperature"])
    s["initial_prompt_max_chars"] = int(s["initial_prompt_max_chars"])
    s["min_word_duration"] = float(s.get("min_word_duration", 0.02))
    s["condition_on_previous_text"] = bool(s["condition_on_previous_text"])
    s["vad_filter"] = bool(s["vad_filter"])

    cfg["lyrics"]["extra_marker_keywords"] = [
        str(x) for x in (cfg["lyrics"].get("extra_marker_keywords") or [])
    ]
    cfg["lyrics"]["drop_unknown_markers"] = bool(cfg["lyrics"].get("drop_unknown_markers", False))
    cfg["lyrics"]["drop_square_brackets"] = bool(cfg["lyrics"].get("drop_square_brackets", True))
    cfg["lyrics"]["keep_blank_lines"] = bool(cfg["lyrics"].get("keep_blank_lines", True))
    _lyr_lang = str(cfg["lyrics"].get("language") or "").strip()
    cfg["lyrics"]["language"] = normalize_lang(_lyr_lang) if _lyr_lang else ""

    # 由 CLI 注入的运行时字段
    cfg.setdefault("_shift", 0.0)


def cuda_available() -> bool:
    """CTranslate2 是否能看到可用 CUDA 设备。"""
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def resolve_device(cfg: Dict[str, Any]) -> Tuple[str, str]:
    """把 device/compute_type 的 auto 解析成具体值。"""
    device = str(cfg["asr"].get("device") or "auto").lower()
    compute = str(cfg["asr"].get("compute_type") or "auto").lower()
    if device == "auto":
        device = "cuda" if cuda_available() else "cpu"
    if compute == "auto":
        compute = "float16" if device == "cuda" else "int8"
    return device, compute


def model_cache_dir(cfg: Dict[str, Any]) -> Optional[str]:
    """模型缓存目录；未配置返回 None（走 HuggingFace 默认缓存）。

    相对路径的解析基准：
      * 配置文件里的 `asr.model_cache_dir` → 配置文件所在目录
        （未读到配置文件时为项目根目录），不依赖当前工作目录；
      * 环境变量 `LYRICS_SYNC_MODEL_DIR` 的相对路径 → 当前工作目录。
    """
    raw_cfg = str(cfg["asr"].get("model_cache_dir") or "").strip()
    raw_env = (os.environ.get("LYRICS_SYNC_MODEL_DIR") or "").strip()
    raw = raw_cfg or raw_env
    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.is_absolute():
        if raw_cfg:
            cfg_path = cfg.get("_config_path")
            base = Path(cfg_path).resolve().parent if cfg_path else PROJECT_ROOT
        else:
            base = Path.cwd()
        path = (base / path).resolve()  # 归一化，避免出现 "samples/../.cache" 这类路径
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


# Whisper 模型名 → HuggingFace 仓库（与 faster-whisper 内置映射一致）
WHISPER_MODEL_REPOS: Dict[str, str] = {
    "large-v3": "Systran/faster-whisper-large-v3",
    "large-v3-turbo": "Systran/faster-whisper-large-v3-turbo",
    "large-v2": "Systran/faster-whisper-large-v2",
    "medium": "Systran/faster-whisper-medium",
    "medium.en": "Systran/faster-whisper-medium.en",
    "small": "Systran/faster-whisper-small",
    "base": "Systran/faster-whisper-base",
    "tiny": "Systran/faster-whisper-tiny",
    "distil-large-v3": "Systran/faster-distil-whisper-large-v3",
}

_SNAPSHOT_REQUIRED = ("config.json", "model.bin", "tokenizer.json", "preprocessor_config.json")
_SNAPSHOT_VOCAB = ("vocabulary.json", "vocabulary.txt")


def hf_repo_id(model: str) -> str:
    """模型名 → HF 仓库 id；本身已是 owner/repo 形式则原样返回。"""
    if model in WHISPER_MODEL_REPOS:
        return WHISPER_MODEL_REPOS[model]
    return model if "/" in model else f"Systran/faster-whisper-{model}"


def hf_snapshot_dir(cache_dir: str | Path, model: str) -> Optional[Path]:
    """模型在 HF 缓存目录里的完整快照路径；不存在或文件不全返回 None。

    HF 缓存结构：`models--<owner>--<repo>/snapshots/<rev>/<模型文件>`，`refs/main` 记录当前修订。
    只做本地文件检查，不访问网络。
    """
    cache = Path(cache_dir)
    repo_dir = cache / ("models--" + hf_repo_id(model).replace("/", "--"))
    snaps = repo_dir / "snapshots"
    if not snaps.is_dir():
        return None
    cands: list[Path] = []
    ref = repo_dir / "refs" / "main"
    if ref.is_file():
        rev = ref.read_text(encoding="utf-8").strip()
        if rev:
            cands.append(snaps / rev)
    cands.extend(sorted((p for p in snaps.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True))
    for snap in cands:
        if not snap.is_dir():
            continue
        if not all((snap / n).is_file() and (snap / n).stat().st_size > 0 for n in _SNAPSHOT_REQUIRED):
            continue
        if any((snap / n).is_file() and (snap / n).stat().st_size > 0 for n in _SNAPSHOT_VOCAB):
            return snap
    return None


def resolve_local_model(model: str, cfg: Dict[str, Any]) -> Optional[str]:
    """`asr.model` 若指向本地平铺模型目录（直接含 model.bin 与 config.json），返回绝对路径。

    相对路径依次按当前工作目录、config.yaml 所在目录（无配置时为项目根目录）、项目根目录查找。
    """
    p = Path(str(model)).expanduser()
    cands: list[Path] = []
    if p.is_absolute():
        cands.append(p)
    else:
        cands.append(Path.cwd() / p)
        cfg_path = cfg.get("_config_path")
        base = Path(cfg_path).resolve().parent if cfg_path else PROJECT_ROOT
        cands.append(base / p)
        cands.append(PROJECT_ROOT / p)
    for c in cands:
        if c.is_dir() and (c / "model.bin").is_file() and (c / "config.json").is_file():
            return str(c.resolve())
    return None
