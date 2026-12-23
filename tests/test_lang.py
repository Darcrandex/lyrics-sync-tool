"""多语种：语种判定、切分与规范形、跨表记相似度。"""

import copy
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from lyrics_sync.align import align, assign_times, similarity  # noqa: E402
from lyrics_sync.config import DEFAULTS  # noqa: E402
from lyrics_sync.lang import (  # noqa: E402
    detect_language,
    fold_cjk,
    fold_latin,
    has_japanese_reading,
    normalize_lang,
    resolve_language,
    word_equivalent,
)
from lyrics_sync.lyrics import flatten_units, parse_lyrics, tokenize  # noqa: E402


def make_cfg():
    return copy.deepcopy(DEFAULTS)


def asr_from(text, lang, start=0.0, step=0.5, prob=0.9):
    out = []
    for k, u in enumerate(tokenize(text, lang)):
        out.append(
            {
                "text": u["display"],
                "norm": u["norm"],
                "type": u["type"],
                "pinyin": u["pinyin"],
                "reading": u["reading"],
                "start": start + k * step,
                "end": start + (k + 1) * step,
                "prob": prob,
            }
        )
    return out


def lyric_from(text, lang):
    return flatten_units(parse_lyrics(text, lang=lang))


class TestLanguageDetection(unittest.TestCase):
    def test_aliases(self):
        self.assertEqual(normalize_lang("zh-CN"), "zh")
        self.assertEqual(normalize_lang("Japanese"), "ja")
        self.assertEqual(normalize_lang(None), "auto")
        self.assertEqual(normalize_lang("fr"), "fr")

    def test_detect(self):
        self.assertEqual(detect_language("夜色把城市的灯都点亮"), "zh")
        self.assertEqual(detect_language("東京タワー きみと"), "ja")
        self.assertEqual(detect_language("오늘 밤에 우리"), "ko")
        self.assertEqual(detect_language("the city lights are calling"), "en")

    def test_resolve_auto(self):
        self.assertEqual(resolve_language("auto", "きみと"), "ja")
        self.assertEqual(resolve_language("ja", "whatever"), "ja")


class TestNormalization(unittest.TestCase):
    def test_latin_folding(self):
        self.assertEqual(fold_latin("Café"), "cafe")
        self.assertEqual(fold_latin("don’t"), "dont")
        self.assertEqual(fold_latin("naïve"), "naive")

    def test_kana_folding(self):
        self.assertEqual(fold_cjk("ラーメン"), "らーめん")   # 片假名→平假名
        self.assertEqual(fold_cjk("ﾗｰﾒﾝ"), "らーめん")       # 半角片假名
        self.assertEqual(fold_cjk("きみと"), "きみと")

    def test_word_equivalence(self):
        self.assertTrue(word_equivalent("walk", "walking"))
        self.assertTrue(word_equivalent("love", "loved"))
        self.assertTrue(word_equivalent("dont", "dont"))
        self.assertFalse(word_equivalent("walk", "wall"))

    def test_english_number_words(self):
        units = tokenize("seven 7", "en")
        self.assertEqual([u["norm"] for u in units], ["7", "7"])

    def test_non_latin_scripts_are_kept(self):
        # 西里尔/希腊文不再被当成标点丢掉
        units = tokenize("Привет мир", "ru")
        self.assertEqual([u["display"] for u in units], ["Привет", "мир"])

    def test_japanese_kana_units(self):
        units = tokenize("ラーメン", "ja")
        self.assertEqual([u["display"] for u in units], ["ラ", "ー", "メ", "ン"])
        self.assertEqual([u["type"] for u in units], ["han"] * 4)

    def test_japanese_kanji_has_no_chinese_pinyin(self):
        units = tokenize("心", "ja")
        self.assertEqual(units[0]["pinyin"], "")   # 日语不能套中文拼音
        if has_japanese_reading():
            self.assertEqual(units[0]["reading"], "こころ")

    def test_zh_keeps_pinyin(self):
        units = tokenize("心", "zh")
        self.assertEqual(units[0]["pinyin"], "xin")
        self.assertEqual(units[0]["reading"], "")


class TestEnglishAlign(unittest.TestCase):
    def test_word_form_difference_still_anchors(self):
        cfg = make_cfg()
        asr = asr_from("i am walking down", "en")
        lyr = lyric_from("I am walk down", "en")
        res = align(asr, lyr, cfg)
        self.assertEqual(len(res["pairs"]), 4)  # walking↔walk 仍锚定

    def test_number_word_matches_digit(self):
        cfg = make_cfg()
        asr = asr_from("seven years", "en")
        lyr = lyric_from("7 years", "en")
        res = align(asr, lyr, cfg)
        self.assertEqual(len(res["pairs"]), 2)

    def test_accent_and_apostrophe(self):
        cfg = make_cfg()
        asr = asr_from("dont cafe", "en")
        lyr = lyric_from("don't café", "en")
        res = align(asr, lyr, cfg)
        self.assertEqual(len(res["pairs"]), 2)

    def test_english_hallucination_dropped(self):
        cfg = make_cfg()
        asr = asr_from("thank you the city lights", "en", start=0.0)
        lyr = lyric_from("the city lights", "en")
        res = align(asr, lyr, cfg)
        self.assertEqual([j for _, j in res["pairs"]], [0, 1, 2])
        units = assign_times(asr, lyr, res["pairs"], duration=10.0, cfg=cfg)
        self.assertTrue(all(u["source"] == "anchor" for u in units))


class TestJapaneseAlign(unittest.TestCase):
    @unittest.skipUnless(has_japanese_reading(), "需要 pykakasi")
    def test_kanji_vs_kana_script(self):
        cfg = make_cfg()
        asr = asr_from("こころ", "ja")       # ASR 输出假名
        lyr = lyric_from("心", "ja")          # 歌词写汉字
        res = align(asr, lyr, cfg)
        self.assertEqual(len(res["pairs"]), 1)

    @unittest.skipUnless(has_japanese_reading(), "需要 pykakasi")
    def test_katakana_vs_hiragana(self):
        cfg = make_cfg()
        asr = asr_from("らめん", "ja")
        lyr = lyric_from("ラーメン", "ja")
        res = align(asr, lyr, cfg)
        self.assertEqual(len(res["pairs"]), 3)  # 长音符被忽略，三字全部锚定

    def test_japanese_pinyin_not_used(self):
        cfg = make_cfg()
        # 中文拼音相同的字，日语读音不同 → 不应被判为同音
        sim = similarity(asr_from("心", "ja")[0], lyric_from("新", "ja")[0], cfg)
        self.assertLess(sim, 0.9)

    def test_japanese_line_units(self):
        lines = parse_lyrics("東京タワー\nきみと歩く", lang="ja")
        self.assertEqual([len(ln["units"]) for ln in lines], [5, 5])


class TestDegenerateTimestamps(unittest.TestCase):
    """faster-whisper 会把整句词时间戳塌缩到同一时刻，同时前面留着正常展开的副本。"""

    def test_real_copy_preferred_over_collapsed_duplicate(self):
        cfg = make_cfg()
        real = [
            {"text": "街", "norm": "街", "type": "han", "pinyin": "", "reading": "", "start": 25.7, "end": 26.5, "prob": 0.9},
            {"text": "灯", "norm": "灯", "type": "han", "pinyin": "", "reading": "", "start": 26.5, "end": 27.1, "prob": 0.9},
        ]
        collapsed = [
            {"text": "街", "norm": "街", "type": "han", "pinyin": "", "reading": "", "start": 29.6, "end": 29.6, "prob": 0.9, "degenerate": True},
            {"text": "灯", "norm": "灯", "type": "han", "pinyin": "", "reading": "", "start": 29.6, "end": 29.6, "prob": 0.9, "degenerate": True},
        ]
        lyr = lyric_from("街灯", "zh")
        res = align(real + collapsed, lyr, cfg)
        units = assign_times(real + collapsed, lyr, res["pairs"], duration=40.0, cfg=cfg)
        self.assertAlmostEqual(units[0]["start"], 25.7)   # 取正常副本，而不是塌缩副本
        self.assertFalse(units[0]["degenerate"])

    def test_collapsed_only_still_anchors(self):
        cfg = make_cfg()
        asr = [
            {"text": "街", "norm": "街", "type": "han", "pinyin": "", "reading": "", "start": 10.0, "end": 10.0, "prob": 0.9, "degenerate": True},
            {"text": "灯", "norm": "灯", "type": "han", "pinyin": "", "reading": "", "start": 10.0, "end": 10.0, "prob": 0.9, "degenerate": True},
        ]
        lyr = lyric_from("街灯", "zh")
        res = align(asr, lyr, cfg)
        self.assertEqual(len(res["pairs"]), 2)   # 没有正常副本时仍然锚定，只是权重低


class TestKoreanAlign(unittest.TestCase):
    def test_korean_syllable_match(self):
        cfg = make_cfg()
        asr = asr_from("오늘밤에", "ko")
        lyr = lyric_from("오늘 밤에", "ko")
        res = align(asr, lyr, cfg)
        self.assertEqual(len(res["pairs"]), 4)


if __name__ == "__main__":
    unittest.main()
