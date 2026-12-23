import copy
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from lyrics_sync.align import align, assign_times, build_sim_matrix, similarity  # noqa: E402
from lyrics_sync.config import DEFAULTS  # noqa: E402
from lyrics_sync.lyrics import flatten_units, parse_lyrics, tokenize  # noqa: E402


def make_cfg():
    return copy.deepcopy(DEFAULTS)


def asr_from(text, start=0.0, step=0.5, prob=0.9):
    """把一段文本变成带等间隔时间的识别单元。"""
    out = []
    for k, u in enumerate(tokenize(text)):
        out.append(
            {
                "text": u["display"],
                "norm": u["norm"],
                "type": u["type"],
                "pinyin": u["pinyin"],
                "start": start + k * step,
                "end": start + (k + 1) * step,
                "prob": prob,
            }
        )
    return out


def lyric_from(text):
    return flatten_units(parse_lyrics(text))


class TestSimilarity(unittest.TestCase):
    def test_exact_and_homophone(self):
        cfg = make_cfg()
        self.assertEqual(similarity(asr_from("星")[0], lyric_from("星")[0], cfg), 1.0)
        # 在/再：拼音完全相同 → 0.9
        self.assertAlmostEqual(similarity(asr_from("在")[0], lyric_from("再")[0], cfg), 0.9)

    def test_near_homophone_fuzzy(self):
        cfg = make_cfg()
        # 心/星：xin vs xing，拼音模糊相似度 * 0.8
        sim = similarity(asr_from("心")[0], lyric_from("星")[0], cfg)
        self.assertGreater(sim, 0.6)
        self.assertLess(sim, 0.9)

    def test_type_mismatch(self):
        cfg = make_cfg()
        self.assertEqual(similarity(asr_from("love")[0], lyric_from("爱")[0], cfg), 0.0)

    def test_unrelated_han_not_matchable(self):
        cfg = make_cfg()
        self.assertEqual(similarity(asr_from("我")[0], lyric_from("他")[0], cfg), 0.0)


class TestSimMatrix(unittest.TestCase):
    def _assert_matches_pairwise(self, asr, lyric, cfg=None):
        cfg = cfg or make_cfg()
        mat = build_sim_matrix(asr, lyric, cfg)
        self.assertEqual(mat.shape, (len(asr), len(lyric)))
        for i, a in enumerate(asr):
            for j, l in enumerate(lyric):
                self.assertEqual(mat[i, j], similarity(a, l, cfg), f"matrix[{i},{j}]")

    def test_crafted_branches_match_pairwise(self):
        """拼音同音/模糊、日语主读音/候选读音/前缀、英文词形与空规范形都逐对一致。"""
        cfg = make_cfg()
        crafted = [
            {"type": "han", "norm": "在", "pinyin": "zai", "reading": "", "readings": []},
            {"type": "han", "norm": "再", "pinyin": "zai", "reading": "", "readings": []},
            {"type": "han", "norm": "星", "pinyin": "xing", "reading": "", "readings": []},
            {"type": "han", "norm": "心", "pinyin": "xin", "reading": "", "readings": []},
            {"type": "han", "norm": "君", "pinyin": "", "reading": "くん", "readings": ["くん", "きみ"]},
            {"type": "han", "norm": "きみ", "pinyin": "", "reading": "きみ", "readings": ["きみ"]},
            {"type": "han", "norm": "き", "pinyin": "", "reading": "き", "readings": ["き"]},
            {"type": "han", "norm": "こえ", "pinyin": "", "reading": "こえ", "readings": ["こえ", "ごえ"]},
            {"type": "han", "norm": "せい", "pinyin": "", "reading": "せい", "readings": ["せい"]},
            {"type": "han", "norm": "", "pinyin": "zai", "reading": "", "readings": []},
            {"type": "word", "norm": "walking", "pinyin": "", "reading": "", "readings": []},
            {"type": "word", "norm": "walk", "pinyin": "", "reading": "", "readings": []},
            {"type": "word", "norm": "loved", "pinyin": "", "reading": "", "readings": []},
            {"type": "word", "norm": "love", "pinyin": "", "reading": "", "readings": []},
            {"type": "word", "norm": "abcde", "pinyin": "", "reading": "", "readings": []},
            {"type": "word", "norm": "abcd", "pinyin": "", "reading": "", "readings": []},
            {"type": "word", "norm": "", "pinyin": "", "reading": "", "readings": []},
        ]
        self._assert_matches_pairwise(crafted, list(reversed(crafted)), cfg)

    def test_tokenized_multi_language_matches_pairwise(self):
        cfg = make_cfg()
        asr = (
            asr_from("夜色在见星心")
            + tokenize("君の声が聞こえる", "ja")
            + tokenize("Walking loved 7", "en")
        )
        lyr = (
            lyric_from("夜色再见星空")
            + tokenize("きみのこえがきこえる", "ja")
            + tokenize("walk love seven", "en")
        )
        self._assert_matches_pairwise(asr, lyr, cfg)

    def test_expansion_mixed_types_and_fast_paths(self):
        """全同类型（唯一键/重复键）与交错混合类型（分段写入/花式回退）都与逐对一致。"""
        cfg = make_cfg()
        self._assert_matches_pairwise(asr_from("夜夜夜色色"), lyric_from("夜色色"), cfg)
        mixed_a, mixed_l = [], []
        for k in range(25):  # 交错 25 段，连续段数 > 16，走花式索引回退
            mixed_a += asr_from("夜色") + asr_from(f"walk{k % 3}")
            mixed_l += lyric_from("夜") + lyric_from(f"walked{k % 2}")
        self._assert_matches_pairwise(mixed_a, mixed_l, cfg)


class TestAlign(unittest.TestCase):
    def test_full_match(self):
        cfg = make_cfg()
        asr = asr_from("夜色把城市")
        lyr = lyric_from("夜色把城市")
        res = align(asr, lyr, cfg)
        self.assertEqual(len(res["pairs"]), 5)
        self.assertEqual([j for _, j in res["pairs"]], [0, 1, 2, 3, 4])

    def test_extra_asr_words_dropped(self):
        """间奏幻听出来的多余识别词被 DP 归为删除，不影响歌词时间。"""
        cfg = make_cfg()
        asr = asr_from("夜色啊啊啊把城市")
        lyr = lyric_from("夜色把城市")
        res = align(asr, lyr, cfg)
        matched_j = [j for _, j in res["pairs"]]
        self.assertEqual(matched_j, [0, 1, 2, 3, 4])
        units = assign_times(asr, lyr, res["pairs"], duration=10.0, cfg=cfg)
        self.assertTrue(all(u["source"] == "anchor" for u in units))
        # “把”取的是识别结果里“把”的时间，而不是幻听词的时间
        idx_ba = next(i for i, u in enumerate(asr) if u["norm"] == "把")
        self.assertAlmostEqual(units[2]["start"], asr[idx_ba]["start"])

    def test_repeated_chorus_matched_in_order(self):
        cfg = make_cfg()
        asr = asr_from("我爱你", start=0.0) + asr_from("我爱你", start=10.0)
        lyr = lyric_from("我爱你我爱你")
        res = align(asr, lyr, cfg)
        self.assertEqual(len(res["pairs"]), 6)
        self.assertEqual([i for i, _ in res["pairs"]], [0, 1, 2, 3, 4, 5])
        units = assign_times(asr, lyr, res["pairs"], duration=20.0, cfg=cfg)
        self.assertTrue(units[3]["start"] >= 9.9)  # 第二遍取第二遍的时间

    def test_missing_second_copy_interpolated(self):
        cfg = make_cfg()
        asr = asr_from("我爱你", start=0.0)
        lyr = lyric_from("我爱你我爱你")
        res = align(asr, lyr, cfg)
        self.assertEqual(len(res["pairs"]), 3)
        units = assign_times(asr, lyr, res["pairs"], duration=20.0, cfg=cfg)
        self.assertEqual([u["source"] for u in units], ["anchor"] * 3 + ["interp"] * 3)
        starts = [u["start"] for u in units]
        self.assertEqual(starts, sorted(starts))

    def test_interpolation_between_anchors(self):
        cfg = make_cfg()
        lyr = lyric_from("一二三四五")
        asr = [dict(asr_from("一")[0], start=0.0, end=1.0),
               dict(asr_from("五")[0], start=9.0, end=10.0)]
        res = align(asr, lyr, cfg)
        units = assign_times(asr, lyr, res["pairs"], duration=12.0, cfg=cfg)
        self.assertEqual(units[0]["source"], "anchor")
        self.assertEqual(units[4]["source"], "anchor")
        for u in units[1:4]:
            self.assertEqual(u["source"], "interp")
        self.assertTrue(1.0 <= units[1]["start"] <= units[2]["start"] <= units[3]["start"] <= 9.0)

    def test_no_anchor_spreads_evenly(self):
        cfg = make_cfg()
        asr = asr_from("完全无关的词")
        lyr = lyric_from("一二三")
        res = align(asr, lyr, cfg)
        self.assertEqual(res["pairs"], [])
        units = assign_times(asr, lyr, res["pairs"], duration=9.0, cfg=cfg)
        self.assertTrue(all(u["source"] == "interp" for u in units))
        self.assertAlmostEqual(units[0]["start"], 0.0)
        self.assertAlmostEqual(units[2]["end"], 9.0)

    def test_homophone_anchor_keeps_lyric_text(self):
        cfg = make_cfg()
        asr = asr_from("在见")
        lyr = lyric_from("再见")
        res = align(asr, lyr, cfg)
        self.assertEqual(len(res["pairs"]), 2)
        units = assign_times(asr, lyr, res["pairs"], duration=5.0, cfg=cfg)
        self.assertEqual([u["display"] for u in units], ["再", "见"])  # 文字仍是原歌词
        self.assertAlmostEqual(units[0]["sim"], 0.9)

    def test_near_homophone_anchor_keeps_lyric_text(self):
        cfg = make_cfg()
        asr = asr_from("心空")
        lyr = lyric_from("星空")
        res = align(asr, lyr, cfg)
        self.assertEqual(len(res["pairs"]), 2)
        units = assign_times(asr, lyr, res["pairs"], duration=5.0, cfg=cfg)
        self.assertEqual([u["display"] for u in units], ["星", "空"])
        self.assertGreater(units[0]["sim"], 0.6)

    def test_empty_inputs(self):
        cfg = make_cfg()
        self.assertEqual(align([], lyric_from("一二"), cfg)["pairs"], [])
        self.assertEqual(align(asr_from("一二"), [], cfg)["pairs"], [])

    def test_single_unit_dimensions(self):
        """1×n / m×1 的边界（只走 D 或只走 I 状态）。"""
        cfg = make_cfg()
        res = align(asr_from("啊夜色"), lyric_from("夜"), cfg)
        self.assertEqual(res["pairs"], [(1, 0)])
        res = align(asr_from("夜"), lyric_from("啊夜色"), cfg)
        self.assertEqual(res["pairs"], [(0, 1)])

    def test_leading_and_trailing_gaps(self):
        """开头/结尾的缺口（D / I 状态的边界与延续）仍能正确锚定与插值。"""
        cfg = make_cfg()
        asr = asr_from("夜把城市")
        lyr = lyric_from("夜色把城市灯")
        res = align(asr, lyr, cfg)
        self.assertEqual(res["pairs"], [(0, 0), (1, 2), (2, 3), (3, 4)])
        units = assign_times(asr, lyr, res["pairs"], duration=6.0, cfg=cfg)
        self.assertEqual(units[1]["source"], "interp")  # 色
        self.assertEqual(units[5]["source"], "interp")  # 灯
        starts = [u["start"] for u in units]
        self.assertEqual(starts, sorted(starts))


if __name__ == "__main__":
    unittest.main()
