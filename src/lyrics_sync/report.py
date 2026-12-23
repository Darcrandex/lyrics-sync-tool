"""④ 置信度评分与质检报告（report.md / report.json）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .render import format_plain_time


def compute_line_metrics(line: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """逐行指标 + 判级。

    matched_ratio   锚定字数 / 总字数
    mean_sim        锚点平均匹配相似度
    mean_prob       锚点对应 ASR 词的平均概率
    weak_ratio      弱锚点（sim < weak_sim）占锚点的比例
    low_prob_ratio  低置信锚点（prob < low_prob）占锚点的比例
    """
    rcfg = cfg["report"]
    units = line.get("units", [])
    total = len(units)
    anchors = [u for u in units if u.get("source") == "anchor"]
    na = len(anchors)

    ratio = (na / total) if total else 0.0
    mean_sim = (sum(float(u.get("sim", 0.0)) for u in anchors) / na) if na else 0.0
    mean_prob = (sum(float(u.get("prob", 0.0)) for u in anchors) / na) if na else 0.0
    weak_sim = float(rcfg["weak_sim"])
    low_prob = float(rcfg["low_prob"])
    weak_n = sum(1 for u in anchors if float(u.get("sim", 0.0)) < weak_sim)
    low_prob_n = sum(1 for u in anchors if float(u.get("prob", 0.0)) < low_prob)
    weak_ratio = (weak_n / na) if na else 0.0
    low_prob_ratio = (low_prob_n / na) if na else 0.0

    if (
        ratio < float(rcfg["check_ratio"])
        or mean_sim < float(rcfg["check_sim"])
        or weak_ratio >= float(rcfg["check_weak_ratio"])
        or low_prob_ratio >= float(rcfg["check_low_prob_ratio"])
    ):
        judgement = "CHECK"
    elif (
        ratio < float(rcfg["warn_ratio"])
        or mean_sim < float(rcfg["warn_sim"])
        or weak_ratio >= float(rcfg["warn_weak_ratio"])
        or low_prob_ratio >= float(rcfg["warn_low_prob_ratio"])
    ):
        judgement = "WARN"
    else:
        judgement = "OK"

    interp = [str(u.get("display", "")) for u in units if u.get("source") != "anchor"]
    if total == 0:
        note = "无对齐单元"
    elif na == 0:
        note = f"整行无锚点（{total} 字全为插值），建议回听"
    elif interp:
        shown = "".join(interp[:8]) + ("…" if len(interp) > 8 else "")
        note = f"{na}/{total} 字锚定，插值字：{shown}"
    else:
        note = "—"
    if (
        weak_ratio >= float(rcfg["warn_weak_ratio"])
        or low_prob_ratio >= float(rcfg["warn_low_prob_ratio"])
    ):
        flag = f"弱锚点 {weak_n}/{na}，低置信 {low_prob_n}/{na}"
        note = f"{note}；{flag}" if note != "—" else flag

    return {
        "total_units": total,
        "anchor_units": na,
        "matched_ratio": round(ratio, 4),
        "mean_sim": round(mean_sim, 4),
        "mean_prob": round(mean_prob, 4),
        "weak_anchor_ratio": round(weak_ratio, 4),
        "low_prob_ratio": round(low_prob_ratio, 4),
        "judgement": judgement,
        "note": note,
    }


def summarize(lines: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    counts = {"lines": len(lines), "OK": 0, "WARN": 0, "CHECK": 0}
    for ln in lines:
        counts[ln.get("judgement", "OK")] = counts.get(ln.get("judgement", "OK"), 0) + 1
    return counts


def _cell(value: Any) -> str:
    """Markdown 表格单元格转义：竖线不破坏列结构，换行折叠成空格。"""
    s = str(value).replace("\r", " ").replace("\n", " ")
    return s.replace("|", "\\|")


def _row(ln: Dict[str, Any]) -> str:
    return (
        f"| {ln['no']:02d} | {format_plain_time(ln['start'])} | {_cell(ln['raw_text'])} | "
        f"{ln['matched_ratio']:.2f} | {ln['mean_sim']:.2f} | {ln['mean_prob']:.2f} | "
        f"{float(ln.get('weak_anchor_ratio', 0.0)):.2f} | "
        f"{float(ln.get('low_prob_ratio', 0.0)):.2f} | "
        f"{ln['judgement']} | {_cell(ln['note'])} |"
    )


_TABLE_HEAD = (
    "| 行号 | 开始时间 | 歌词 | 锚定率 | 平均相似度 | ASR 平均概率 | 弱锚点率 | 低置信率 | 判定 | 备注 |\n"
    "|---|---|---|---|---|---|---|---|---|---|"
)


def build_report_md(lines: Sequence[Dict[str, Any]], meta: Dict[str, Any]) -> str:
    counts = summarize(lines)
    out: List[str] = ["# 歌词对齐质检报告", ""]
    if meta.get("title"):
        out.append(f"- 歌曲：{meta['title']}")
    out.append(
        f"- 识别：{meta.get('engine', '-')} / {meta.get('model', '-')} / "
        f"语种 {meta.get('language', '-')}"
    )
    if meta.get("duration"):
        out.append(f"- 音频时长：{float(meta['duration']):.2f}s")
    out.append(f"- 歌词有效行数：{counts['lines']}")
    out.append(
        f"- 判定：OK {counts['OK']} / WARN {counts['WARN']} / CHECK {counts['CHECK']}"
    )
    if meta.get("elapsed_asr") is not None or meta.get("elapsed_align") is not None:
        out.append(
            f"- 耗时：识别 {float(meta.get('elapsed_asr') or 0.0):.1f}s，"
            f"对齐+渲染 {float(meta.get('elapsed_align') or 0.0):.2f}s"
        )
    out.append("")

    attention = [ln for ln in lines if ln["judgement"] in ("CHECK", "WARN")]
    attention.sort(key=lambda x: (0 if x["judgement"] == "CHECK" else 1, x["no"]))
    out.append("## 需人工关注（CHECK 优先）")
    out.append("")
    if attention:
        out.append(_TABLE_HEAD)
        out.extend(_row(ln) for ln in attention)
    else:
        out.append("无 —— 所有行均达到 OK 标准。")
    out.append("")

    out.append("## 全量明细")
    out.append("")
    out.append(_TABLE_HEAD)
    out.extend(_row(ln) for ln in lines)
    out.append("")
    return "\n".join(out)


def write_reports(
    lines: Sequence[Dict[str, Any]],
    meta: Dict[str, Any],
    outdir: str | Path,
    cfg: Dict[str, Any],
    pairs: Optional[Sequence[Tuple[int, int]]] = None,
) -> Tuple[Path, Path]:
    """写 report.md 与 report.json，返回两者路径。"""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    enriched: List[Dict[str, Any]] = []
    for ln in lines:
        item = {
            "no": ln["no"],
            "raw_text": ln["raw_text"],
            "blank_before": int(ln.get("blank_before", 0) or 0),
            "start": round(float(ln["start"]), 4),
            "end": round(float(ln["end"]), 4),
            "line_end": round(float(ln.get("line_end", ln["end"])), 4),
        }
        item.update(compute_line_metrics(ln, cfg))
        item["units"] = [
            {
                "display": u.get("display"),
                "norm": u.get("norm"),
                "type": u.get("type"),
                "start": round(float(u["start"]), 4),
                "end": round(float(u["end"]), 4),
                "source": u.get("source"),
                "sim": u.get("sim"),
                "prob": u.get("prob"),
                "asr_idx": u.get("asr_idx"),
            }
            for u in ln.get("units", [])
        ]
        enriched.append(item)

    md_path = outdir / "report.md"
    md_path.write_text(build_report_md(enriched, meta), encoding="utf-8", newline="\n")

    payload: Dict[str, Any] = {
        "meta": meta,
        "summary": summarize(enriched),
        "lines": enriched,
    }
    if pairs is not None:
        payload["pairs"] = [[int(i), int(j)] for i, j in pairs]

    json_path = outdir / "report.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return md_path, json_path
