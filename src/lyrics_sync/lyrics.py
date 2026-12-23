"""歌词解析：清洗结构标记 → 切分对齐单元 → 拼音/读音化。

产出两份逐字对应的数据：
  * raw_text —— 给播放器显示的原样文本（保留标点与大小写）
  * units    —— 给对齐用的规范化单元序列（中日韩按单字、其余按单词）

每个单元记录 (line_no, unit_index, display, norm, type, pinyin, reading, disp_start, disp_end)，
其中 disp_start/disp_end 是该单元在 raw_text 中的字符区间，渲染增强 LRC 时靠它回填标签。

语种口径见 lang.py：pinyin 只在中文时计算，reading 只在日语时计算。
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:  # pypinyin 是核心依赖，但允许缺失时降级为“仅字面匹配”
    from pypinyin import lazy_pinyin
except ImportError:  # pragma: no cover
    lazy_pinyin = None

from .lang import (
    candidate_readings,
    fold_cjk,
    fold_word,
    is_cjk_char,
    is_ideograph,
    normalize_lang,
    readings_for_text,
    resolve_language,
    to_reading_ja,
)

# 只有真正的汉字才转拼音
_IDEOGRAPH_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_APOSTROPHES = "'’ʼ`"

# 行首可能残留的 LRC 时间戳（防御：输入被误粘了带时间的歌词）
_TIMESTAMP_PREFIX_RE = re.compile(r"^\s*(?:\[\s*\d{1,3}:\d{2}(?:[.:]\d{1,3})?\s*\]\s*)+")
_TIMESTAMP_ONLY_RE = re.compile(r"^\d{1,3}:\d{2}(?:[.:]\d{1,3})?$")
# LRC 元信息标签
_META_TAG_RE = re.compile(r"^(ti|ar|al|by|offset|length|re|ve|la|au)\s*:", re.IGNORECASE)

_SQUARE_LINE_RE = re.compile(r"^\[(.+)\]$")

_BRACKET_PATTERNS = [
    _SQUARE_LINE_RE,
    re.compile(r"^【(.+)】$"),
    re.compile(r"^（(.+)）$"),
    re.compile(r"^\((.+)\)$"),
]
# 方括号（中括号）内容一律视为“提供给 AI 的制作说明”，默认整段删除
_SQUARE_OPEN = "[［"
_SQUARE_CLOSE = "]］"
_INLINE_BRACKET_RE = re.compile(r"【[^【】]*】")
_INLINE_PAREN_RE = re.compile(r"（([^（）]*)）|\(([^()]*)\)")

# 段落标记关键词（规范化后比较：小写、去数字、去分隔符）
_TAG_KEYWORDS = {
    "verse", "chorus", "prechorus", "postchorus", "bridge", "intro", "outro",
    "interlude", "instrumental", "hook", "refrain", "rap", "skit", "break",
    "solo", "fade", "transition", "coda", "breakdown", "buildup", "drop",
    "主歌", "副歌", "预副歌", "桥段", "前奏", "间奏", "尾奏", "过渡", "引子",
    "尾声", "合唱", "说唱", "纯音乐", "伴奏", "念白", "对话", "重复", "和声", "合声",
}
_TAG_STRIP_RE = re.compile(r"[\d\s\-_·・.一二三四五六七八九十①②③④⑤⑥]+")


def read_text(path: str | Path) -> str:
    """读取歌词文本，兼容 UTF-8 / UTF-8-BOM / GB18030。"""
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def normalize_tag(text: str) -> str:
    """把标记内容规范化，便于和关键词表比较。"""
    return _TAG_STRIP_RE.sub("", text.strip().lower())


def is_structure_marker(line: str, extra_keywords: Sequence[str] = (),
                        drop_unknown: bool = False, drop_square: bool = True) -> bool:
    """整行是否只是段落/元信息标记（应丢弃）。

    drop_square=False（--keep-square-brackets）时，方括号包裹的段落标记
    （[Intro]、[Verse 1] 等）视为歌词保留；LRC 元信息标签与纯时间戳仍丢弃。
    """
    s = line.strip()
    extra = {normalize_tag(x) for x in extra_keywords}
    for pat in _BRACKET_PATTERNS:
        m = pat.match(s)
        if not m:
            continue
        inner = m.group(1).strip()
        if _TIMESTAMP_ONLY_RE.match(inner):
            return True
        if _META_TAG_RE.match(inner):
            return True
        if not drop_square and pat is _SQUARE_LINE_RE:
            return False  # 保留方括号内容：整行当作歌词
        key = normalize_tag(inner)
        if key in _TAG_KEYWORDS or key in extra:
            return True
        return bool(drop_unknown)
    return False


def strip_square_brackets(text: str, in_bracket: bool = False) -> Tuple[str, bool]:
    """删除中括号（[] / ［］）内的全部内容。

    这类内容是给 AI 的制作说明（``[Intro]``、``[Music Box and Soft Room Tone]`` 等），
    不属于歌词。未闭合的括号会跨行生效：返回 (清理后的文本, 是否仍处在括号内)。
    """
    out: List[str] = []
    for ch in text:
        if in_bracket:
            if ch in _SQUARE_CLOSE:
                in_bracket = False
            continue
        if ch in _SQUARE_OPEN:
            in_bracket = True
            continue
        if ch in _SQUARE_CLOSE:
            continue  # 孤立的闭合符：括号块的残留，直接丢掉
        out.append(ch)
    return "".join(out), in_bracket


def clean_inline_markers(text: str, extra_keywords: Sequence[str] = (),
                         drop_square: bool = True) -> str:
    """去掉行内残留标记：中括号内容一律去掉；圆括号类仅在内容是已知标记词时去掉。"""
    if drop_square:
        text, _ = strip_square_brackets(text)
    text = _INLINE_BRACKET_RE.sub("", text)
    extra = {normalize_tag(x) for x in extra_keywords}

    def _repl(m: re.Match) -> str:
        inner = m.group(1) if m.group(1) is not None else (m.group(2) or "")
        key = normalize_tag(inner)
        if key in _TAG_KEYWORDS or key in extra:
            return ""
        return m.group(0)

    return _INLINE_PAREN_RE.sub(_repl, text)


def to_pinyin(text: str) -> str:
    """汉字 → 无声调拼音；非汉字返回空串。"""
    if not text or not _IDEOGRAPH_RE.match(text[0]) or lazy_pinyin is None:
        return ""
    try:
        return "".join(lazy_pinyin(text)).lower()
    except Exception:  # pragma: no cover
        return ""


def _make_unit(text: str, i: int, j: int, lang: str = "zh", reading: str = "") -> Dict[str, Any]:
    disp = text[i:j]
    if is_cjk_char(disp[0]):
        unit = {
            "display": disp,
            "norm": fold_cjk(disp),
            "type": "han",
            "pinyin": "",
            "reading": "",
            "readings": [],
            "disp_start": i,
            "disp_end": j,
        }
        if lang == "zh" and is_ideograph(disp[0]):
            unit["pinyin"] = to_pinyin(disp)
        elif lang == "ja":
            unit["reading"] = reading or to_reading_ja(disp)
            unit["readings"] = candidate_readings(disp, unit["reading"])
        return unit
    return {
        "display": disp,
        "norm": fold_word(disp, lang),
        "type": "word",
        "pinyin": "",
        "reading": "",
        "readings": [],
        "disp_start": i,
        "disp_end": j,
    }


def tokenize(text: str, lang: str = "zh") -> List[Dict[str, Any]]:
    """把一行文本切成对齐单元。

    汉字/假名/谚文按单字；其余文字（拉丁、西里尔、希腊、数字…）按连续字母数字成词；
    标点与空白跳过。lang 决定规范形与是否计算拼音/读音。
    """
    lang = normalize_lang(lang)
    if lang == "auto":
        lang = resolve_language("auto", text)
    readings = readings_for_text(text) if lang == "ja" else []
    units: List[Dict[str, Any]] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if is_cjk_char(ch):
            units.append(_make_unit(text, i, i + 1, lang, readings[i] if i < len(readings) else ""))
            i += 1
            continue
        if ch.isalnum():
            j = i + 1
            while j < n:
                c = text[j]
                if c.isalnum() and not is_cjk_char(c):
                    j += 1
                elif c in _APOSTROPHES and j + 1 < n and text[j + 1].isalnum():
                    j += 1  # 保留词内撇号：don't
                else:
                    break
            units.append(_make_unit(text, i, j, lang))
            i = j
            continue
        i += 1  # 标点、空格等不参与匹配
    return units


def parse_lyrics(
    text: str,
    cfg: Optional[Dict[str, Any]] = None,
    lang: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """解析歌词全文，返回有效行列表。

    每行：{"no": 行号(从1起), "raw_text": 显示文本, "units": [单元...]}
    lang 缺省时取 cfg["language"]（或 auto，按文本自动判断）。
    """
    cfg = cfg or {}
    extra = cfg.get("extra_marker_keywords") or []
    drop_unknown = bool(cfg.get("drop_unknown_markers", False))
    drop_square = bool(cfg.get("drop_square_brackets", True))
    keep_blanks = bool(cfg.get("keep_blank_lines", True))
    lang = resolve_language(lang if lang is not None else cfg.get("language"), text)

    lines: List[Dict[str, Any]] = []
    no = 0
    in_bracket = False
    pending_blanks = 0  # 已遇到但尚未归属的空行数（被丢弃的标记行不会清零）
    for raw in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        s = raw.strip()
        if not s:
            pending_blanks += 1
            continue
        s = _TIMESTAMP_PREFIX_RE.sub("", s).strip()
        if not s:
            pending_blanks += 1
            continue
        if drop_square:
            s, in_bracket = strip_square_brackets(s, in_bracket)
            s = s.strip()
            if not s:
                continue
        if is_structure_marker(s, extra, drop_unknown, drop_square):
            continue
        s = clean_inline_markers(s, extra, drop_square).strip()
        if not s:
            continue
        units = tokenize(s, lang)
        if not units:
            continue  # 纯标点/纯符号行不算有效行
        no += 1
        for idx, u in enumerate(units):
            u["line_no"] = no
            u["unit_index"] = idx
        # 空行作为分段保留：段首/段间/段尾都算，渲染时补时间戳
        blank_before = pending_blanks if keep_blanks else 0
        pending_blanks = 0
        lines.append({"no": no, "raw_text": s, "units": units, "blank_before": blank_before})
        lines[-1]["blank_after"] = 0
    if keep_blanks and pending_blanks and lines:
        lines[-1]["blank_after"] = pending_blanks  # 文件末尾的空行挂到最后一行的行尾
    if drop_square and in_bracket:
        print(
            "[lyrics] 警告：歌词末尾有未闭合的中括号，其后的内容已被当作制作说明丢弃，请检查输入",
            file=sys.stderr,
        )
    return lines


def build_initial_prompt(lines: Sequence[Dict[str, Any]], max_chars: int = 200) -> str:
    """取歌词开头若干行作为 ASR 的 initial_prompt，降低同音错字。"""
    if max_chars <= 0:
        return ""
    out: List[str] = []
    total = 0
    for ln in lines:
        t = ln["raw_text"]
        if out and total + len(t) > max_chars:
            break
        out.append(t)
        total += len(t)
        if total >= max_chars:
            break
    return "\n".join(out)[:max_chars]


def flatten_units(lines: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """把所有行的单元按顺序摊平成一维序列（对齐层的输入）。"""
    out: List[Dict[str, Any]] = []
    for ln in lines:
        out.extend(ln["units"])
    return out


def dump_units_json(lines: Sequence[Dict[str, Any]], path: str | Path) -> None:
    payload = {
        "lines": [
            {
                "no": ln["no"],
                "raw_text": ln["raw_text"],
                "blank_before": int(ln.get("blank_before", 0) or 0),
                "blank_after": int(ln.get("blank_after", 0) or 0),
                "units": ln["units"],
            }
            for ln in lines
        ]
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
