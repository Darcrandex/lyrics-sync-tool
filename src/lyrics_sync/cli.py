"""命令行入口。

    lyrics-sync run      完整四步流水线（预处理 → 识别 → 对齐 → 渲染与质检）
    lyrics-sync realign  复用 asr_words.json，只重做对齐与渲染（秒级）
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from . import __version__
from .align import align, assign_times
from .config import load_config
from .lang import has_japanese_reading, normalize_lang, resolve_language
from .lyrics import build_initial_prompt, dump_units_json, flatten_units, parse_lyrics, read_text
from .preprocess import probe_duration, separate_vocals, sha256_file, to_wav16k
from .render import render_enhanced, render_lrc, render_srt, render_vtt, write_text
from .report import compute_line_metrics, summarize, write_reports
from .timeline import build_timeline
from .transcribe import load_asr, save_asr, transcribe

_UNSAFE_CHARS = '/\\:*?"<>|'


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--lyrics", required=True, help="原歌词文本文件（纯文本，无时间戳）")
    p.add_argument("--outdir", required=True, help="输出目录")
    p.add_argument("--config", default=None, help="配置文件路径（默认 ./config.yaml 或项目根 config.yaml）")
    p.add_argument("--lang", default=None, help="语种，如 zh / en / ja / ko；auto = 按歌词文本自动判断")
    p.add_argument("--model", default=None, help="模型名，默认 large-v3")
    p.add_argument("--engine", default=None, help="faster-whisper | mlx-whisper")
    p.add_argument("--device", default=None, help="cuda | cpu | auto")
    p.add_argument("--compute-type", default=None, help="float16 | int8_float16 | int8 | auto")
    p.add_argument("--title", default=None, help="歌名（写入 LRC 头部并作为文件名）")
    p.add_argument("--artist", default=None, help="歌手")
    p.add_argument("--album", default=None, help="专辑")
    p.add_argument("--shift", type=float, default=None, help="整体平移秒数，正数后移")
    p.add_argument("--enhanced", dest="enhanced", action="store_true", default=None, help="产出增强 LRC（默认开）")
    p.add_argument("--no-enhanced", dest="enhanced", action="store_false", help="不产出增强 LRC")
    p.add_argument("--srt", dest="srt", action="store_true", default=None, help="产出 SRT（默认开）")
    p.add_argument("--no-srt", dest="srt", action="store_false", help="不产出 SRT")
    p.add_argument("--vtt", dest="vtt", action="store_true", default=None, help="产出 WebVTT")
    p.add_argument(
        "--drop-unknown-markers",
        dest="drop_unknown_markers",
        action="store_true",
        default=None,
        help="整行被圆括号/【】包住且不是已知标记词时也当作标记丢弃"
        "（中括号 [] 内容已默认无条件删除，见 --keep-square-brackets）",
    )
    p.add_argument(
        "--keep-square-brackets",
        dest="keep_square_brackets",
        action="store_true",
        default=None,
        help="保留中括号 [] 内的内容并作为歌词"
        "（默认删除：它们通常是给 AI 的制作说明；LRC 元信息标签与时间戳仍丢弃）",
    )
    p.add_argument(
        "--no-blank-lines",
        dest="keep_blank_lines",
        action="store_false",
        default=None,
        help="不保留歌词原文的空行（默认保留，作为分段标记写入 LRC）",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lyrics-sync",
        description="为 AI 生成歌曲生成带时间戳的 LRC / 增强 LRC（ASR 只当时间探针，文字以原歌词为准）",
    )
    parser.add_argument("--version", action="version", version=f"lyrics-sync {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="完整四步流水线")
    _add_common(run)
    run.add_argument("--audio", required=True, help="音频文件（MP3/WAV/FLAC/M4A）")
    run.add_argument("--from-asr", dest="from_asr", default=None, help="导入外部引擎/在线 API 的词级时间戳 JSON")
    run.add_argument("--separate-vocals", dest="separate_vocals", action="store_true", help="先用 Demucs 分离人声再识别")
    run.add_argument(
        "--vad", dest="vad", action="store_true", default=None,
        help="开启 VAD 过滤（默认关；歌唱场景实测会严重掉锚点，仅在幻听失控时试）",
    )
    run.add_argument(
        "--no-vad", dest="vad", action="store_false",
        help="关闭 VAD 过滤（覆盖 config.yaml 里的 asr.vad_filter: true）",
    )
    run.add_argument("--resume", action="store_true", help="若已有识别结果且音频哈希一致则跳过识别")

    realign = sub.add_parser("realign", help="复用识别结果，只重做对齐与渲染（秒级）")
    _add_common(realign)
    realign.add_argument("--asr", required=True, help="asr_words.json 路径")
    realign.add_argument("--audio", default=None, help="可选：用于取真实音频时长")

    return parser


def _apply_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> None:
    asr = cfg["asr"]
    if getattr(args, "lang", None):
        # --lang 是最高优先级：同时覆盖识别语种与歌词单元规范语种。
        # 只改 asr.language 的话，config 里的 lyrics.language 会在 _resolve_lang 中
        # 优先命中，导致命令行指定的语种被静默忽略。
        lang = normalize_lang(args.lang)
        asr["language"] = lang
        cfg["lyrics"]["language"] = lang
    if args.model:
        asr["model"] = args.model
    if args.engine:
        asr["engine"] = args.engine
    if args.device:
        asr["device"] = args.device
    if args.compute_type:
        asr["compute_type"] = args.compute_type
    if getattr(args, "vad", None) is not None:
        asr["vad_filter"] = bool(args.vad)
    if args.shift is not None:
        cfg["_shift"] = float(args.shift)
    if getattr(args, "drop_unknown_markers", None):
        cfg["lyrics"]["drop_unknown_markers"] = True
    if getattr(args, "keep_square_brackets", None):
        cfg["lyrics"]["drop_square_brackets"] = False
    if getattr(args, "keep_blank_lines", None) is not None:
        cfg["lyrics"]["keep_blank_lines"] = bool(args.keep_blank_lines)

    out = cfg["output"]
    if args.enhanced is not None:
        out["enhanced"] = bool(args.enhanced)
    if args.srt is not None:
        out["srt"] = bool(args.srt)
    if args.vtt is not None:
        out["vtt"] = bool(args.vtt)


def _safe_name(name: str) -> str:
    out = "".join("_" if c in _UNSAFE_CHARS else c for c in name).strip()
    return out or "song"


def _stem(args: argparse.Namespace, asr: Dict[str, Any]) -> str:
    if args.title:
        return _safe_name(args.title)
    audio = getattr(args, "audio", None)
    if audio:
        return _safe_name(Path(audio).stem)
    meta_path = (asr.get("meta") or {}).get("audio_path")
    if meta_path:
        return _safe_name(Path(str(meta_path)).stem)
    return "song"


def _peek_language(path: str | Path) -> Optional[str]:
    """只读 asr_words.json 的 meta.language（realign 时用来决定单元规范形）。"""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None
    meta = data.get("meta") or {}
    return meta.get("unit_language") or meta.get("language")


def _resolve_lang(cfg: Dict[str, Any], text: str, hint: Optional[str] = None) -> str:
    """确定对齐单元的语种：lyrics.language（--lang 会写入这里）/ 已有识别结果的语种 / asr.language / 文本自动判断。"""
    raw = cfg["lyrics"].get("language") or hint or cfg["asr"].get("language")
    lang = resolve_language(raw, text)
    cfg["_lang"] = lang
    if lang == "ja" and not has_japanese_reading():
        print(
            "[warn] 未安装 pykakasi，日语汉字↔假名的跨表记匹配会失效"
            "（pip install pykakasi）",
            file=sys.stderr,
        )
    return lang


def _load_lyrics(
    args: argparse.Namespace, cfg: Dict[str, Any], debug: Path, lang: Optional[str] = None
) -> List[Dict[str, Any]]:
    text = read_text(args.lyrics)
    lang = _resolve_lang(cfg, text, lang)
    lines = parse_lyrics(text, cfg.get("lyrics"), lang=lang)
    if not lines:
        raise SystemExit(f"歌词解析后没有有效行，请检查输入文件: {args.lyrics}")
    print(f"[lyrics] 语种 {lang}，有效行 {len(lines)}，对齐单元 {len(flatten_units(lines))}")
    dump_units_json(lines, debug / "lyric_units.json")
    return lines


def _resume_ok(asr_path: Path, audio_sha: str) -> bool:
    try:
        data = json.loads(asr_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (data.get("meta") or {}).get("audio_sha256") == audio_sha


def _finish(
    asr: Dict[str, Any],
    lines: List[Dict[str, Any]],
    duration: float,
    cfg: Dict[str, Any],
    args: argparse.Namespace,
    outdir: Path,
    t_start: float,
    elapsed_asr: float,
) -> int:
    t0 = time.time()
    debug = outdir / "debug"
    debug.mkdir(parents=True, exist_ok=True)

    asr_units = asr.get("words", [])
    lyric_units = flatten_units(lines)
    result = align(asr_units, lyric_units, cfg)
    aligned = assign_times(asr_units, lyric_units, result["pairs"], duration, cfg)
    timeline = build_timeline(lines, aligned, duration, cfg)

    (debug / "aligned.json").write_text(
        json.dumps(
            {
                "duration": duration,
                "score": result["score"],
                "pairs": [[int(i), int(j)] for i, j in result["pairs"]],
                "units": aligned,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    asr_meta = asr.get("meta") or {}
    stem = _stem(args, asr)
    meta: Dict[str, Any] = {
        "title": args.title or stem,
        "artist": args.artist,
        "album": args.album,
        "by": cfg["output"].get("by", "lyrics-sync"),
        "duration": duration,
        "engine": asr_meta.get("engine"),
        "model": asr_meta.get("model"),
        "language": asr_meta.get("language"),
        "unit_language": cfg.get("_lang"),
        "asr_units": len(asr_units),
        "lyric_units": len(lyric_units),
        "elapsed_asr": round(elapsed_asr, 3),
    }

    files: List[Path] = [write_text(outdir / f"{stem}.lrc", render_lrc(timeline, meta))]
    if cfg["output"].get("enhanced", True):
        files.append(write_text(outdir / f"{stem}.enhanced.lrc", render_enhanced(timeline, meta)))
    if cfg["output"].get("srt", True):
        files.append(write_text(outdir / f"{stem}.srt", render_srt(timeline)))
    if cfg["output"].get("vtt", False):
        files.append(write_text(outdir / f"{stem}.vtt", render_vtt(timeline)))

    elapsed_align = time.time() - t0
    meta["elapsed_align"] = round(elapsed_align, 3)
    md_path, json_path = write_reports(timeline, meta, outdir, cfg, pairs=result["pairs"])
    files.extend([md_path, json_path])

    for ln in timeline:
        ln.update(compute_line_metrics(ln, cfg))
    counts = summarize(timeline)

    print("[done] 输出文件:")
    for f in files:
        print(f"  - {f}")
    print(
        f"[done] 总行数 {counts['lines']} | OK {counts['OK']} | WARN {counts['WARN']} | "
        f"CHECK {counts['CHECK']}"
    )
    print(
        f"[done] 锚点 {len(result['pairs'])}/{len(lyric_units)} 字，"
        f"识别 {elapsed_asr:.1f}s，对齐+渲染 {elapsed_align:.2f}s，"
        f"总计 {time.time() - t_start:.1f}s"
    )
    if counts["CHECK"]:
        print(f"[warn] 有 {counts['CHECK']} 行建议人工回听，详见 {md_path}")
    return 0


def cmd_run(args: argparse.Namespace, cfg: Dict[str, Any]) -> int:
    t_start = time.time()
    audio = Path(args.audio)
    if not audio.is_file():
        raise SystemExit(f"音频文件不存在: {audio}")

    outdir = Path(args.outdir)
    debug = outdir / "debug"
    debug.mkdir(parents=True, exist_ok=True)

    duration = probe_duration(audio)
    lines = _load_lyrics(args, cfg, debug)
    lang = cfg.get("_lang")

    asr_path = debug / "asr_words.json"
    audio_sha = sha256_file(audio)
    elapsed_asr = 0.0

    if args.from_asr:
        asr = load_asr(args.from_asr, lang=lang, min_duration=float(cfg["asr"]["min_word_duration"]))
        asr.setdefault("meta", {})["imported_from"] = str(args.from_asr)
        save_asr(asr_path, asr)
        print(f"[run] 使用外部识别结果: {args.from_asr}")
    elif args.resume and asr_path.is_file() and _resume_ok(asr_path, audio_sha):
        asr = load_asr(asr_path, lang=lang, min_duration=float(cfg["asr"]["min_word_duration"]))
        save_asr(asr_path, asr)  # 规范化规则可能已更新，回写保证 debug 产物与内存一致
        print(f"[run] 复用已有识别结果: {asr_path}")
    else:
        src: Path = audio
        if args.separate_vocals:
            src = separate_vocals(audio, outdir / "separated")
            print(f"[run] 人声分离完成: {src}")
        wav = to_wav16k(src, debug / "audio_16k.wav")
        prompt = build_initial_prompt(lines, int(cfg["asr"]["initial_prompt_max_chars"]))
        t0 = time.time()
        asr = transcribe(wav, cfg, initial_prompt=prompt, unit_lang=lang)
        elapsed_asr = time.time() - t0
        asr.setdefault("meta", {}).update(
            {"audio_path": str(audio), "audio_sha256": audio_sha, "audio_duration": duration}
        )
        save_asr(asr_path, asr)
        print(f"[run] 识别完成: {len(asr.get('words', []))} 个时间单元，用时 {elapsed_asr:.1f}s")

    return _finish(asr, lines, duration, cfg, args, outdir, t_start, elapsed_asr)


def cmd_realign(args: argparse.Namespace, cfg: Dict[str, Any]) -> int:
    t_start = time.time()
    outdir = Path(args.outdir)
    debug = outdir / "debug"
    debug.mkdir(parents=True, exist_ok=True)

    hint = None if args.lang else _peek_language(args.asr)
    lines = _load_lyrics(args, cfg, debug, lang=hint)
    asr = load_asr(args.asr, lang=cfg.get("_lang"), min_duration=float(cfg["asr"]["min_word_duration"]))
    if args.audio:
        duration = probe_duration(args.audio)
    else:
        duration = float((asr.get("meta") or {}).get("audio_duration") or 0.0)
        if duration <= 0:
            words = asr.get("words") or []
            duration = max((float(w.get("end", 0.0) or 0.0) for w in words), default=0.0)

    return _finish(asr, lines, duration, cfg, args, outdir, t_start, 0.0)


def _format_error(exc: BaseException) -> str:
    """把常见异常转成一行可读错误（ffmpeg 失败带 stderr 末几行，不抛 traceback）。"""
    if isinstance(exc, subprocess.CalledProcessError):
        cmd = exc.cmd
        cmd_s = " ".join(str(c) for c in cmd) if isinstance(cmd, (list, tuple)) else str(cmd)
        err = exc.stderr
        if isinstance(err, bytes):
            err = err.decode("utf-8", "replace")
        lines = [ln for ln in (err or "").strip().splitlines() if ln.strip()]
        tail = " | ".join(lines[-3:]) if lines else ""
        msg = f"外部命令失败（退出码 {exc.returncode}）: {cmd_s}"
        return f"{msg} —— {tail}" if tail else msg
    if isinstance(exc, OSError) and getattr(exc, "filename", None):
        return f"{exc.strerror or exc} [{exc.filename}]"
    return str(exc)


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
        _apply_overrides(cfg, args)
        if args.command == "run":
            return cmd_run(args, cfg)
        return cmd_realign(args, cfg)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError, yaml.YAMLError) as exc:
        print(f"[error] {_format_error(exc)}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
