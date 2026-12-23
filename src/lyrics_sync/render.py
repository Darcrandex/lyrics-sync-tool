"""④ 渲染：标准 LRC / 增强 LRC（A2 逐字）/ SRT / WebVTT。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


def _centiseconds(seconds: float) -> int:
    cs = int(round(float(seconds) * 100))
    return cs if cs > 0 else 0


def format_lrc_time(seconds: float) -> str:
    """[mm:ss.xx] —— 厘秒精度，分钟两位，超过 99 分钟按三位输出。"""
    cs = _centiseconds(seconds)
    mm, rem = divmod(cs, 6000)
    ss, cc = divmod(rem, 100)
    return f"[{mm:02d}:{ss:02d}.{cc:02d}]" if mm < 100 else f"[{mm:03d}:{ss:02d}.{cc:02d}]"


def format_tag_time(seconds: float) -> str:
    """<mm:ss.xx> —— 增强 LRC 的行内标签。"""
    return format_lrc_time(seconds).replace("[", "<").replace("]", ">")


def format_plain_time(seconds: float) -> str:
    """mm:ss.xx（无括号，报告里用）。"""
    return format_lrc_time(seconds)[1:-1]


def format_srt_time(seconds: float) -> str:
    """HH:MM:SS,mmm"""
    ms = int(round(float(seconds) * 1000))
    ms = ms if ms > 0 else 0
    hh, rem = divmod(ms, 3600000)
    mm, rem = divmod(rem, 60000)
    ss, mmm = divmod(rem, 1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d},{mmm:03d}"


def format_vtt_time(seconds: float) -> str:
    return format_srt_time(seconds).replace(",", ".")


def _mmss(seconds: float) -> str:
    total = int(round(float(seconds)))
    return f"{total // 60:02d}:{total % 60:02d}"


def _tag_value(value: Any) -> str:
    """LRC 元信息取值转义：换行折成空格，方括号换成全角，避免破坏 [tag:value] 结构。"""
    s = str(value).replace("\r", " ").replace("\n", " ")
    return s.replace("[", "［").replace("]", "］")


def _header(meta: Dict[str, Any]) -> List[str]:
    head: List[str] = []
    if meta.get("title"):
        head.append(f"[ti:{_tag_value(meta['title'])}]")
    if meta.get("artist"):
        head.append(f"[ar:{_tag_value(meta['artist'])}]")
    if meta.get("album"):
        head.append(f"[al:{_tag_value(meta['album'])}]")
    if meta.get("by"):
        head.append(f"[by:{_tag_value(meta['by'])}]")
    head.append("[offset:0]")
    if meta.get("duration"):
        head.append(f"[length:{_mmss(meta['duration'])}]")
    return head


def _blank_times(
    prev: Optional[Dict[str, Any]],
    nxt: Optional[Dict[str, Any]],
    count: int,
    duration: float = 0.0,
) -> List[float]:
    """count 个空行各自的时间戳。

    空行代表“上一段唱完”的时刻：第一个落在上一行的行尾（line_end），其余在
    [上一行行尾, 下一行开始] 之间均分，保证严格递增且不与下一行时间戳相同。
    段首空行落在 [0, 第一行开始]；段尾空行落在 [最后一行行尾, 音频时长]。
    """
    if count <= 0:
        return []
    if prev is None:
        lo = 0.0
    else:
        lo = max(float(prev.get("line_end", prev["end"])), float(prev["start"]))
    if nxt is None:
        hi = max(float(duration or 0.0), lo)
    else:
        hi = float(nxt["start"])
    span = hi - lo
    if span >= 0.01 * count:
        return [lo + span * k / count for k in range(count)]
    if span > 0:  # 空间不足：贴着区间起点按 0.01s 递增，不越过 hi
        return [min(lo + 0.01 * k, hi) for k in range(count)]
    return [lo] * count  # 极端兜底（时间轴规整后理论上不会出现）


def _body_with_blanks(
    lines: Sequence[Dict[str, Any]], meta: Dict[str, Any], render_line
) -> List[str]:
    """按原文顺序输出：空行写成只有时间戳的行（[mm:ss.xx]），其余交给 render_line。"""
    duration = float(meta.get("duration") or 0.0)
    body: List[str] = []
    for idx, ln in enumerate(lines):
        n = int(ln.get("blank_before", 0) or 0)
        if n:
            prev = lines[idx - 1] if idx > 0 else None
            for t in _blank_times(prev, ln, n, duration):
                body.append(format_lrc_time(t))
        body.append(render_line(ln))
    tail = int(lines[-1].get("blank_after", 0) or 0) if lines else 0
    if tail:
        for t in _blank_times(lines[-1], None, tail, duration):
            body.append(format_lrc_time(t))
    return body


def render_lrc(lines: Sequence[Dict[str, Any]], meta: Optional[Dict[str, Any]] = None) -> str:
    """标准 LRC：一行一个时间戳；重复副歌展开为多条。

    歌词原文里的空行会保留，并补上时间戳（只有时间戳、没有文字的行）。
    """
    meta = meta or {}
    body = _body_with_blanks(
        lines, meta, lambda ln: f"{format_lrc_time(ln['start'])}{ln['raw_text']}"
    )
    return "\n".join(_header(meta) + body) + "\n"


def render_enhanced_line(line: Dict[str, Any]) -> str:
    """[行开始]<字开始>字<字开始>字…<行结束>"""
    parts = [format_lrc_time(line["start"])]
    text = line["raw_text"]
    units = line.get("units", [])
    ui = 0
    i = 0
    n = len(text)
    while i < n:
        if ui < len(units) and units[ui]["disp_start"] < i:
            ui += 1  # 防御：单元区间与文本错位时跳过该单元
            continue
        if ui < len(units) and units[ui]["disp_start"] == i:
            u = units[ui]
            parts.append(format_tag_time(float(u["start"])))
            parts.append(text[u["disp_start"]:u["disp_end"]])
            i = u["disp_end"]
            ui += 1
        else:
            parts.append(text[i])
            i += 1
    parts.append(format_tag_time(float(line.get("line_end", line["end"]))))
    return "".join(parts)


def render_enhanced(lines: Sequence[Dict[str, Any]], meta: Optional[Dict[str, Any]] = None) -> str:
    meta = meta or {}
    body = _body_with_blanks(lines, meta, render_enhanced_line)
    return "\n".join(_header(meta) + body) + "\n"


def render_srt(lines: Sequence[Dict[str, Any]]) -> str:
    """SRT 字幕：空行是块分隔符，不能用来表示分段，故不写入歌词原文的空行。"""
    blocks: List[str] = []
    for idx, ln in enumerate(lines, start=1):
        start = format_srt_time(float(ln["start"]))
        end = format_srt_time(float(ln.get("line_end", ln["end"])))
        blocks.append(f"{idx}\n{start} --> {end}\n{ln['raw_text']}\n")
    return "\n".join(blocks)


def render_vtt(lines: Sequence[Dict[str, Any]]) -> str:
    blocks = ["WEBVTT\n"]
    for ln in lines:
        start = format_vtt_time(float(ln["start"]))
        end = format_vtt_time(float(ln.get("line_end", ln["end"])))
        blocks.append(f"{start} --> {end}\n{ln['raw_text']}\n")
    return "\n".join(blocks)


def write_text(path: str | Path, text: str, bom: bool = False) -> Path:
    """写文本文件；默认 UTF-8 无 BOM（bom=True 供老播放器兼容）。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
    return p
