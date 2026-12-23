"""语种与文字规范化。

对齐层只认“规范化单元”，而不同语种的规范化口径不同：

  * zh  汉字按单字，相似度走无声调拼音（解决 星/心、在/再 这类同音错字）
  * ja  汉字/假名按单字，相似度走假名读音（解决 汉字↔假名、片假名↔平假名 的表记差异）
  * ko  谚文按音节，相似度走字面
  * en 及其它拉丁字母语言  按单词，相似度走去重音/去撇号后的词形 + 轻量词干
  * 其它文字（西里尔、希腊、泰文…）  按“连续字母数字”成词，走字面相似度

注意：日语汉字绝不能套用中文拼音 —— 「心」中文读 xin、日语读 こころ，
用拼音比对只会制造噪声，所以拼音只在 lang == "zh" 时计算。
"""

from __future__ import annotations

import unicodedata
from typing import Optional

# ---------------------------------------------------------------- 语种归一

_LANG_ALIASES = {
    "": "auto",
    "auto": "auto",
    "zh": "zh", "zh-cn": "zh", "zh-hans": "zh", "zh-tw": "zh", "zh-hant": "zh",
    "cmn": "zh", "chinese": "zh", "中文": "zh",
    "ja": "ja", "jp": "ja", "jpn": "ja", "japanese": "ja", "日语": "ja", "日文": "ja",
    "ko": "ko", "kor": "ko", "korean": "ko", "韩语": "ko",
    "en": "en", "eng": "en", "english": "en", "英语": "en", "英文": "en",
}
# 其余拉丁字母语言（法/西/德/意/葡…）统一按 en 的词级口径处理
_LATIN_LANGS = {
    "fr", "es", "de", "it", "pt", "nl", "sv", "da", "no", "fi", "pl", "cs",
    "tr", "id", "ms", "vi", "ro", "hu", "ca",
}


def normalize_lang(lang: Optional[str]) -> str:
    """把各种写法收敛成内部语种码；未知语种原样返回小写。"""
    if lang is None:
        return "auto"
    key = str(lang).strip().lower().replace("_", "-")
    if key in _LANG_ALIASES:
        return _LANG_ALIASES[key]
    if key in _LATIN_LANGS:
        return key
    return key or "auto"


# ---------------------------------------------------------------- 字符分类

# 汉字（含扩展 A 区与兼容区）
_IDEOGRAPH_RANGES = ((0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x2FA1F))
# 假名（含半角片假名）
_KANA_RANGES = ((0x3040, 0x30FF), (0xFF66, 0xFF9F))
# 谚文（音节 + 字母 + 兼容字母）
_HANGUL_RANGES = ((0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F))
# 其它需要按单字切分的 CJK 符号：々 〆 〇
_CJK_SYMBOL_RANGES = ((0x3005, 0x3007),)

_CJK_RANGES = _IDEOGRAPH_RANGES + _KANA_RANGES + _HANGUL_RANGES + _CJK_SYMBOL_RANGES


def _in_ranges(ch: str, ranges) -> bool:
    o = ord(ch)
    for lo, hi in ranges:
        if lo <= o <= hi:
            return True
    return False


def is_ideograph(ch: str) -> bool:
    return bool(ch) and _in_ranges(ch[0], _IDEOGRAPH_RANGES)


def is_kana(ch: str) -> bool:
    return bool(ch) and _in_ranges(ch[0], _KANA_RANGES)


def is_cjk_char(ch: str) -> bool:
    """汉字 / 假名 / 谚文 / 々〇 等：按单字切分成一个对齐单元。"""
    return bool(ch) and _in_ranges(ch[0], _CJK_RANGES)


# ---------------------------------------------------------------- 语种检测

def detect_language(text: str) -> str:
    """按文字构成猜语种（只看歌词文本，不依赖 ASR）。"""
    kana = hangul = han = latin = 0
    for ch in text:
        if is_kana(ch):
            kana += 1
        elif _in_ranges(ch, _HANGUL_RANGES):
            hangul += 1
        elif is_ideograph(ch):
            han += 1
        elif ch.isalpha():
            latin += 1
    if kana:
        return "ja"          # 出现假名基本就是日语
    if hangul and hangul >= han:
        return "ko"
    if han:
        return "zh"
    if latin:
        return "en"
    return "en"


def resolve_language(lang: Optional[str], text: str = "") -> str:
    """auto 时按歌词文本猜语种；否则返回归一后的语种码。"""
    code = normalize_lang(lang)
    if code == "auto":
        return detect_language(text or "")
    return code


# ---------------------------------------------------------------- 折叠

_APOSTROPHES = "'’ʼ`"


def fold_cjk(text: str) -> str:
    """CJK 折叠：NFKC（半角片假名→全角）→ 片假名→平假名 → 小写。

    长音符「ー」保留：识别结果与歌词通常写法一致，保留才能逐字锚定；
    写法不一致（ラーメン / ラメン）时只是这一个单元落到插值，不影响整行。
    """
    t = unicodedata.normalize("NFKC", text)
    out = []
    for ch in t:
        o = ord(ch)
        if 0x30A1 <= o <= 0x30F6:      # ァ..ヶ → ぁ..ゖ
            ch = chr(o - 0x60)
        out.append(ch)
    return "".join(out).lower()


def fold_latin(text: str) -> str:
    """拉丁折叠：NFKD 去重音 → 去撇号 → 小写（don't→dont，café→cafe）。"""
    t = unicodedata.normalize("NFKD", text)
    t = "".join(c for c in t if not unicodedata.combining(c))
    for a in _APOSTROPHES[1:]:
        t = t.replace(a, "'")
    return t.replace("'", "").lower()


# 英文数字词 → 数字：解决歌词写 "7"、ASR 输出 "seven"
_EN_NUM_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18",
    "nineteen": "19", "twenty": "20", "thirty": "30", "forty": "40",
    "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80", "ninety": "90",
}


def fold_word(text: str, lang: str = "en") -> str:
    """非 CJK 单元的规范形。"""
    base = fold_latin(text)
    if lang == "en" and base in _EN_NUM_WORDS:
        return _EN_NUM_WORDS[base]
    return base


_EN_SUFFIXES = ("ing", "ed", "es", "s")


def stem_en(word: str) -> str:
    """极轻量英文词干：只削常见后缀，用于 walk/walking、love/loved 这类词形差异。"""
    for suf in _EN_SUFFIXES:
        if len(word) - len(suf) >= 3 and word.endswith(suf):
            return word[: -len(suf)]
    return word


def word_equivalent(a: str, b: str) -> bool:
    """两个英文词是否可视为同一词的不同词形（词干相同或互为短前缀）。"""
    if not a or not b:
        return False
    if a == b:
        return True
    sa, sb = stem_en(a), stem_en(b)
    if sa == sb and len(sa) >= 3:
        return True
    if sa + "e" == sb or sb + "e" == sa:  # love / loved（削 ed 后差一个 e）
        return True
    short, long = (sa, sb) if len(sa) <= len(sb) else (sb, sa)
    return len(short) >= 4 and long.startswith(short) and (len(long) - len(short)) <= 3


# ---------------------------------------------------------------- 日语读音

_KAKASI = None
_KAKASI_TRIED = False
_READING_CACHE: dict = {}


def _get_kakasi():
    global _KAKASI, _KAKASI_TRIED
    if not _KAKASI_TRIED:
        _KAKASI_TRIED = True
        try:
            import pykakasi

            _KAKASI = pykakasi.kakasi()
        except Exception:  # pragma: no cover - 未安装时降级
            _KAKASI = None
    return _KAKASI


def has_japanese_reading() -> bool:
    """是否具备日语读音能力（未装 pykakasi 时只能做字面/假名匹配）。"""
    return _get_kakasi() is not None


def to_reading_ja(text: str) -> str:
    """汉字/假名 → 平假名读音（折叠后）。未装 pykakasi 或失败时返回空串。"""
    if not text:
        return ""
    if text in _READING_CACHE:
        return _READING_CACHE[text]
    kks = _get_kakasi()
    reading = ""
    if kks is not None:
        try:
            reading = fold_cjk("".join(p.get("hira", "") for p in kks.convert(text)))
        except Exception:  # pragma: no cover
            reading = ""
    if len(_READING_CACHE) < 20000:
        _READING_CACHE[text] = reading
    return reading


_KANWA = None
_KANWA_TRIED = False
_KANJI_READING_CACHE: dict = {}
_MAX_CANDIDATES = 6


def _get_kanwa():
    global _KANWA, _KANWA_TRIED
    if not _KANWA_TRIED:
        _KANWA_TRIED = True
        try:
            from pykakasi.kanji import Kanwa

            _KANWA = Kanwa()
        except Exception:  # pragma: no cover - 未安装时降级
            _KANWA = None
    return _KANWA


def kanji_readings(ch: str) -> list:
    """单字汉字的全部读音候选（折叠后的平假名），取不到返回空列表。

    pykakasi 的 Kanwa 词典里存着多读音：君 → くん/きみ、僕 → ぼく/しもべ。
    歌词写假名（きみ）而识别输出汉字（君）时，靠候选读音才能对上。
    """
    if not ch or not is_ideograph(ch):
        return []
    cached = _KANJI_READING_CACHE.get(ch)
    if cached is not None:
        return cached
    out: list = []
    kanwa = _get_kanwa()
    if kanwa is not None:
        try:
            table = kanwa.load(ch) or {}
            for entry in table.get(ch, []) or []:
                reading = fold_cjk(entry[0]) if isinstance(entry, (tuple, list)) else fold_cjk(str(entry))
                if reading and reading not in out:
                    out.append(reading)
        except Exception:  # pragma: no cover
            out = []
    out = out[:_MAX_CANDIDATES]
    _KANJI_READING_CACHE[ch] = out
    return out


def candidate_readings(ch: str, reading: str = "") -> list:
    """一个 CJK 字符的读音候选集合：假名就是它自己，汉字 = 上下文读音 + 词典多读音。

    单假名候选（生 → き/は/う、夜 → や/よ）会被丢弃：它们几乎能和任何假名单元前缀匹配，
    只会制造假锚点；主读音仍保留在 reading 字段里参与精确匹配。
    """
    if not is_ideograph(ch):
        folded = fold_cjk(ch)
        return [folded] if folded else []
    out: list = []
    if reading and len(reading) >= 2:
        out.append(reading)
    for r in kanji_readings(ch):
        if len(r) >= 2 and r not in out:
            out.append(r)
    return out[:_MAX_CANDIDATES]


_LINE_READING_CACHE: dict = {}


def readings_for_text(text: str) -> list:
    """按整行上下文取读音，返回与 text 等长的逐字符读音列表（非 CJK 字符为 ""）。

    单字取读音会丢掉上下文（君 单独读 くん），按整行分词后再把读音摊到每个字上，
    复合词（東京→とうきょう）也能拿到较合理的切分。
    """
    if not text:
        return []
    cached = _LINE_READING_CACHE.get(text)
    if cached is not None:
        return cached
    out = [""] * len(text)
    kks = _get_kakasi()
    if kks is not None:
        try:
            items = kks.convert(text)
        except Exception:  # pragma: no cover
            items = []
        cursor = 0
        for item in items:
            orig = item.get("orig") or ""
            if not orig:
                continue
            idx = text.find(orig, cursor)
            if idx < 0:
                continue
            cursor = idx + len(orig)
            hira = fold_cjk(item.get("hira") or "")
            n = len(orig)
            if not hira or not n:
                continue
            for k, ch in enumerate(orig):
                if is_cjk_char(ch):
                    out[idx + k] = hira[k * len(hira) // n: (k + 1) * len(hira) // n]
    if len(_LINE_READING_CACHE) < 20000:
        _LINE_READING_CACHE[text] = out
    return out
