"""④ 时间轴规整：整体平移与截断、单调性约束、极短间隙均摊、行级时间与尾音余量。"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence


def _clamp(value: float, lo: float, hi: float) -> float:
    return lo if value < lo else hi if value > hi else value


def apply_shift(units: Sequence[Dict[str, Any]], shift: float, duration: float) -> None:
    """整体平移时间（正数后移），并截断到 [0, duration]。"""
    if not shift:
        return
    for u in units:
        u["start"] = _clamp(float(u["start"]) + shift, 0.0, duration)
        u["end"] = _clamp(float(u["end"]) + shift, 0.0, duration)
        if u["end"] < u["start"]:
            u["end"] = u["start"]


def enforce_monotonic(
    units: Sequence[Dict[str, Any]], min_char_gap: float, duration: float
) -> None:
    """强制 start 非降、end 不越过下一个 start；相邻间隔过小的字做均摊。"""
    if not units:
        return

    for u in units:
        u["start"] = _clamp(float(u["start"]), 0.0, duration)
        u["end"] = _clamp(float(u["end"]), 0.0, duration)
        if u["end"] < u["start"]:
            u["end"] = u["start"]

    # 1) start 非降
    for k in range(1, len(units)):
        if units[k]["start"] < units[k - 1]["start"]:
            units[k]["start"] = units[k - 1]["start"]
        if units[k]["end"] < units[k]["start"]:
            units[k]["end"] = units[k]["start"]

    # 2) 极短间隙（< min_char_gap）均摊，避免“同一时刻蹦出两个字”
    n = len(units)
    i = 1
    while i < n:
        if units[i]["start"] - units[i - 1]["start"] < min_char_gap:
            a = i - 1
            b = i
            while b + 1 < n and units[b + 1]["start"] - units[b]["start"] < min_char_gap:
                b += 1
            window_start = units[a]["start"]
            window_end = max(units[b]["end"], units[b]["start"] + min_char_gap)
            if b + 1 < n:
                window_end = min(window_end, max(units[b + 1]["start"], window_start))
            window_end = min(window_end, duration)
            count = b - a + 1
            step = max((window_end - window_start) / count, 0.0)
            for idx in range(count):
                u = units[a + idx]
                u["start"] = window_start + idx * step
                u["end"] = u["start"] + step
            i = b + 1
        else:
            i += 1

    # 3) end 不越过下一个 start，且不越界
    for k in range(n):
        nxt = units[k + 1]["start"] if k + 1 < n else duration
        if units[k]["end"] > nxt:
            units[k]["end"] = max(units[k]["start"], nxt)
        if units[k]["end"] > duration:
            units[k]["end"] = duration


def build_timeline(
    lines: Sequence[Dict[str, Any]],
    units: Sequence[Dict[str, Any]],
    duration: float,
    cfg: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """把对齐后的单元整理成行级时间轴。

    返回的行结构：{"no", "raw_text", "units", "start", "end", "line_end", "tail"}
      start    行首字开始时间（LRC 只记录这个）
      end      末字结束时间
      line_end 带尾音余量的行结束时间（增强 LRC / 字幕用）
    """
    t = cfg["timeline"]
    shift = float(cfg.get("_shift", 0.0) or 0.0)

    apply_shift(units, shift, duration)
    enforce_monotonic(units, float(t["min_char_gap"]), duration)

    by_line: Dict[int, List[Dict[str, Any]]] = {}
    for u in units:
        by_line.setdefault(int(u["line_no"]), []).append(u)

    out: List[Dict[str, Any]] = []
    for ln in lines:
        us = by_line.get(int(ln["no"]), [])
        out.append(
            {
                "no": ln["no"],
                "raw_text": ln["raw_text"],
                "blank_before": int(ln.get("blank_before", 0) or 0),
                "blank_after": int(ln.get("blank_after", 0) or 0),
                "units": us,
                "start": float(us[0]["start"]) if us else 0.0,
                "end": float(us[-1]["end"]) if us else 0.0,
            }
        )

    # 最小行距：不足则把后一行整体后移（极罕见，仅插值异常时触发）
    min_gap = float(t["line_min_gap"])
    for k in range(1, len(out)):
        prev_start = out[k - 1]["start"]
        cur = out[k]
        if cur["start"] - prev_start < min_gap:
            delta = min_gap - (cur["start"] - prev_start)
            # 不能把行推过音频末尾；否则截断到剩余空间，保持不越界且不改写前面的行
            delta = min(delta, max(duration - cur["start"], 0.0))
            for u in cur["units"]:
                u["start"] = min(float(u["start"]) + delta, duration)
                u["end"] = min(float(u["end"]) + delta, duration)
                if u["end"] < u["start"]:
                    u["end"] = u["start"]
            cur["start"] = min(cur["start"] + delta, duration)
            cur["end"] = min(cur["end"] + delta, duration)

    # 尾音余量
    tail_max = float(t["tail_max"])
    tail_ratio = float(t["tail_ratio"])
    last_tail_max = float(t["last_tail_max"])
    for k, ln in enumerate(out):
        if k + 1 < len(out):
            nxt = out[k + 1]["start"]
            # 行结束严格早于下一行开始；两行起点因越过时长被截到同一点时退化为不越过起点
            limit = max(nxt - 0.01, ln["start"])
            tail = min(tail_max, tail_ratio * max(nxt - ln["end"], 0.0))
            line_end = min(ln["end"] + tail, limit)
            line_end = max(line_end, min(ln["end"], limit))
        else:
            tail = min(last_tail_max, max(duration - ln["end"], 0.0))
            line_end = min(ln["end"] + tail, duration)
        line_end = _clamp(line_end, ln["start"], duration)
        ln["line_end"] = line_end
        ln["tail"] = max(line_end - ln["end"], 0.0)

    return out
