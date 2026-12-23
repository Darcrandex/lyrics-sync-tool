"""② 语音识别：把各引擎的词级时间戳统一成 asr_words.json 结构。

统一后的每个单元：
    {"idx", "text", "norm", "type", "pinyin", "start", "end", "prob"}
汉字块会被按字数均分拆成单字，拉丁词整体保留，后续对齐层只认“时间单元”。
"""

from __future__ import annotations

import json
import os
import site
import sys
import tempfile
import wave
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import (  # noqa: F401
    hf_snapshot_dir,
    model_cache_dir,
    resolve_device,
    resolve_local_model,
)
from .lang import normalize_lang
from .lyrics import tokenize

# 规范化规则版本：规则变更时递增，旧 asr_words.json 会被自动重建
NORM_VERSION = 3


def prepare_cuda_dlls() -> List[str]:
    """Windows：把 pip 版 nvidia-* 包里的 cuBLAS/cuDNN DLL 目录加入搜索路径。

    CTranslate2 在 GPU 上推理需要 cublas64_12.dll 与 cudnn*.dll；按技术方案 §5.3
    它们随 pip 包安装，但默认不在 DLL 搜索路径里，这里自动补上，免去手工改 PATH。
    返回实际加入的目录列表。
    """
    if os.name != "nt":
        return []
    added: List[str] = []
    roots: List[str] = []
    try:
        roots.extend(p for p in site.getsitepackages() if p)
    except Exception:  # pragma: no cover
        pass
    for root in roots:
        for sub in ("cublas", "cudnn", "cuda_nvrtc", "cuda_runtime"):
            d = Path(root) / "nvidia" / sub / "bin"
            if d.is_dir():
                os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
                try:
                    os.add_dll_directory(str(d))  # type: ignore[attr-defined]
                except (AttributeError, OSError):  # pragma: no cover
                    pass
                added.append(str(d))
    return added


def _split_word(
    text: str, start: float, end: float, prob: float, lang: str = "zh", min_duration: float = 0.02
) -> List[Dict[str, Any]]:
    """把一个识别词块按字符权重均分时间，拆成对齐单元。

    faster-whisper 偶尔会把一整句的词时间戳塌缩到同一时刻（时长≈0），同时前面还留着
    一份正常展开的副本。这类单元标成 degenerate，对齐时降权，避免抢走正常副本的锚点。
    """
    units = tokenize(text, lang)
    if not units:
        return []
    weights = [max(len(u["display"]), 1) for u in units]
    total = float(sum(weights))
    span = max(float(end) - float(start), 0.0)
    degenerate = span < min_duration
    out: List[Dict[str, Any]] = []
    acc = 0.0
    for u, w in zip(units, weights):
        s = float(start) + span * acc / total
        acc += w
        e = float(start) + span * acc / total
        out.append(
            {
                "text": u["display"],
                "norm": u["norm"],
                "type": u["type"],
                "pinyin": u["pinyin"],
                "reading": u["reading"],
                "readings": u.get("readings", []),
                "start": round(s, 4),
                "end": round(e, 4),
                "prob": prob,
                "degenerate": degenerate,
            }
        )
    return out


def normalize_words(
    words: Sequence[Dict[str, Any]], lang: str = "zh", min_duration: float = 0.02
) -> List[Dict[str, Any]]:
    """任意来源的词级时间戳 → 对齐单元序列（去标点、拆多字词块、补 idx）。

    lang 必须与歌词侧一致，否则两侧规范形不同（拼音/读音/折叠规则都对不上）。
    """
    out: List[Dict[str, Any]] = []
    for w in words:
        text = str(w.get("text", "") or "")
        if not text.strip():
            continue
        start = float(w.get("start", 0.0) or 0.0)
        end = float(w.get("end", start) or start)
        raw_prob = w.get("prob", w.get("probability", 1.0))
        try:
            prob = float(raw_prob)
        except (TypeError, ValueError):
            prob = 1.0
        out.extend(_split_word(text, start, end, prob, lang, min_duration))
    for idx, u in enumerate(out):
        u["idx"] = idx
    return out


def save_asr(path: str | Path, data: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_asr(
    path: str | Path, lang: Optional[str] = None, min_duration: Optional[float] = None
) -> Dict[str, Any]:
    """读取 asr_words.json；外部引擎/在线 API 的原始词表会自动规范化。

    lang 给定时按该语种重建规范形（norm/pinyin/reading），避免用错语种口径；
    缺省时沿用文件里已有的字段，只在字段缺失时才重建。
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    words = data.get("words") or []
    meta = data.setdefault("meta", {})
    want = normalize_lang(lang) if lang else ""
    stored = normalize_lang(meta.get("unit_language") or meta.get("language"))
    # 只要保留了原始 text 就重建规范形：单字重建是幂等的，且能跟上规范化规则的变更
    # （例如长音符「ー」的处理）。外部导入的词表若没有 text 字段则原样使用。
    rebuild = bool(words) and all("text" in w for w in words) and (
        not all(("norm" in w and "type" in w) for w in words)
        or want not in ("", "auto")
        or meta.get("norm_version") != NORM_VERSION
    )
    if rebuild:
        words = normalize_words(
            words,
            want if want not in ("", "auto") else stored or "zh",
            float(min_duration if min_duration is not None else 0.02),
        )
        meta["unit_language"] = want if want not in ("", "auto") else stored or "zh"
        meta["norm_version"] = NORM_VERSION
    data["words"] = words
    return data


def _read_pcm_wav(path: Path) -> Optional[np.ndarray]:
    """读 16kHz / 单声道 / 16bit PCM WAV → float32 [-1,1]；格式不符返回 None。"""
    try:
        with wave.open(str(path), "rb") as w:
            if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
                return None
            frames = w.readframes(w.getnframes())
    except (wave.Error, OSError):
        return None
    if not frames:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def load_audio_16k(path: str | Path) -> np.ndarray:
    """把音频读成 16kHz 单声道 float32 数组。

    优先直接读我们预处理产出的 PCM WAV；其他格式用 ffmpeg 转码后再读。
    这样绕开引擎内部解码器（PyAV 版本差异），保证各平台解码结果一致。
    """
    p = Path(path)
    audio = _read_pcm_wav(p)
    if audio is None:
        from .preprocess import to_wav16k

        # 临时文件放系统临时目录并自动清理，避免污染输入音频所在目录
        with tempfile.TemporaryDirectory(prefix="lyrics_sync_") as tmpdir:
            tmp = Path(tmpdir) / f"{p.stem}_16k.wav"
            to_wav16k(p, tmp)
            audio = _read_pcm_wav(tmp)
    if audio is None:
        raise RuntimeError(f"无法解码音频: {p}")
    return audio


def transcribe(
    audio_path: str | Path,
    cfg: Dict[str, Any],
    initial_prompt: str = "",
    unit_lang: Optional[str] = None,
) -> Dict[str, Any]:
    """按配置的后端识别音频，返回 {"meta": {...}, "words": [...]}。

    unit_lang 是对齐单元的规范化语种（一般由歌词文本判定）；它与 ASR 的识别语种
    可以不同 —— 例如识别语种填 auto 时，Whisper 自己检测，但单元规范形要跟着歌词走。
    """
    engine = str(cfg["asr"].get("engine") or "faster-whisper").lower().replace("_", "-")
    if engine == "faster-whisper":
        raw, meta = _run_faster_whisper(audio_path, cfg, initial_prompt)
    elif engine == "mlx-whisper":
        raw, meta = _run_mlx_whisper(audio_path, cfg, initial_prompt)
    else:
        raise ValueError(f"未知的识别引擎: {engine}（支持 faster-whisper / mlx-whisper）")

    lang = normalize_lang(unit_lang or meta.get("language") or cfg["asr"]["language"])
    if lang == "auto":
        lang = "zh"
    words = normalize_words(raw, lang, float(cfg["asr"].get("min_word_duration", 0.02)))
    meta.setdefault("generated_at", datetime.now().isoformat(timespec="seconds"))
    meta["unit_language"] = lang
    meta["norm_version"] = NORM_VERSION
    meta["word_count"] = len(words)
    return {"meta": meta, "words": words}


def _run_faster_whisper(
    audio_path: str | Path, cfg: Dict[str, Any], initial_prompt: str
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    from faster_whisper import WhisperModel

    asr = cfg["asr"]
    device, compute = resolve_device(cfg)
    if device == "cuda":
        added = prepare_cuda_dlls()
        if added:
            print(f"[asr] 已加载 CUDA 运行库目录: {len(added)} 个", file=sys.stderr, flush=True)
    kwargs: Dict[str, Any] = {"device": device, "compute_type": compute}
    cache = model_cache_dir(cfg)
    if cache:
        kwargs["download_root"] = cache

    # 本地已有模型时走离线加载：不再访问 HuggingFace，避免重复下载校验或断网失败
    model_arg = str(asr["model"])
    local_dir = resolve_local_model(model_arg, cfg)  # asr.model 直接指向平铺模型目录
    if local_dir:
        model_arg = local_dir
        kwargs["local_files_only"] = True
    elif cache and hf_snapshot_dir(cache, model_arg):
        kwargs["local_files_only"] = True

    print(f"[asr] 加载模型 {model_arg} (device={device}, compute_type={compute})", file=sys.stderr, flush=True)
    model = WhisperModel(model_arg, **kwargs)

    audio = load_audio_16k(audio_path)  # 自行解码，喂数组而非路径
    asr_lang = normalize_lang(asr["language"])
    segments, info = model.transcribe(
        audio,
        language=None if asr_lang == "auto" else asr_lang,  # None = 让 Whisper 自己检测
        word_timestamps=True,                                  # 逐词时间戳：全链路数据源
        beam_size=int(asr["beam_size"]),
        temperature=float(asr["temperature"]),                 # 0 = 贪心确定性输出
        condition_on_previous_text=bool(asr["condition_on_previous_text"]),
        vad_filter=bool(asr["vad_filter"]),
        initial_prompt=initial_prompt or None,
    )

    raw: List[Dict[str, Any]] = []
    for seg in segments:  # 生成器，遍历时才真正推理
        for w in (seg.words or []):
            prob = getattr(w, "probability", None)
            raw.append(
                {
                    "text": w.word,
                    "start": float(w.start),
                    "end": float(w.end),
                    "prob": float(prob) if prob is not None else 1.0,
                }
            )
        print(
            f"[asr] {seg.start:7.2f}s → {seg.end:7.2f}s  {seg.text.strip()}",
            file=sys.stderr,
            flush=True,
        )

    meta = {
        "engine": "faster-whisper",
        "model": asr["model"],
        "language": str(getattr(info, "language", "") or asr_lang),
        "device": device,
        "compute_type": compute,
        "audio_duration": float(getattr(info, "duration", 0.0) or 0.0),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    return raw, meta


def _run_mlx_whisper(
    audio_path: str | Path, cfg: Dict[str, Any], initial_prompt: str
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    import mlx_whisper  # 仅 Apple Silicon

    asr = cfg["asr"]
    asr_lang = normalize_lang(asr["language"])
    # 与 faster-whisper 路径一致：自行解码成 16k 单声道数组再喂模型，
    # 不走 mlx-whisper 内部解码器（保证各平台解码口径一致）
    audio = load_audio_16k(audio_path)
    result = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=asr["model"],
        language=None if asr_lang == "auto" else asr_lang,
        word_timestamps=True,
        temperature=float(asr["temperature"]),
        condition_on_previous_text=bool(asr["condition_on_previous_text"]),
        initial_prompt=initial_prompt or None,
    )

    raw: List[Dict[str, Any]] = []
    for seg in result.get("segments", []):
        for w in seg.get("words", []) or []:
            raw.append(
                {
                    "text": w.get("word", ""),
                    "start": float(w.get("start", 0.0)),
                    "end": float(w.get("end", 0.0)),
                    "prob": float(w.get("probability", 1.0) or 1.0),
                }
            )

    meta = {
        "engine": "mlx-whisper",
        "model": asr["model"],
        "language": str(result.get("language") or asr_lang),
        "device": "metal",
        "compute_type": "float16",
        "audio_duration": float(len(audio)) / 16000.0,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    return raw, meta
