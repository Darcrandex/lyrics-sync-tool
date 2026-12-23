"""③ 强制对齐：Needleman–Wunsch（Gotoh 仿射空位）+ 锚点赋时 + 区间插值。

问题形式化：识别单元序列 A = a₁…a_m（带 start/end/prob），歌词单元序列 L = l₁…l_n。
求保序匹配集合 M 使总得分最大 —— 用全局动态规划精确求解，O(m·n)，m、n 数千量级。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rapidfuzz import fuzz, process

from .lang import stem_en, word_equivalent

NEG = float("-inf")

# 极小位置偏置：只在得分完全相同的歧义情形下起作用，偏向更靠前的歌词单元。
# 例：重复段落 ASR 只识别出一遍时，两种配法得分相同，这里保证“识别到的是第一遍”，
# 其余遍走插值并被质检标为 CHECK。
_POS_BIAS = 1e-10


def _align_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return cfg["align"] if "align" in cfg else cfg


def _unit_key(unit: Dict[str, Any]) -> Tuple[str, str, str, str, Tuple[str, ...]]:
    cands = unit.get("readings") or []
    return (
        str(unit.get("type") or "han"),
        str(unit.get("norm") or ""),
        str(unit.get("pinyin") or ""),
        str(unit.get("reading") or ""),
        tuple(str(c) for c in cands),
    )


def _reading_match(ar: str, lr: str, ac: Tuple[str, ...], lc: Tuple[str, ...], cfg: Dict[str, Any]) -> float:
    """日语读音匹配：主读音 → 候选读音 → 前缀包含 → 模糊。

    候选读音来自 pykakasi 的多读音词典（君 → くん/きみ），用于歌词写假名、
    识别输出汉字（きみ ↔ 君）这类跨表记情形。
    """
    if ar and lr and ar == lr:
        return float(cfg["reading_exact_sim"])
    a_set = ac or ((ar,) if ar else ())
    l_set = lc or ((lr,) if lr else ())
    if a_set and l_set:
        for a in a_set:
            for l in l_set:
                if a and a == l:
                    return float(cfg["reading_candidate_sim"])
    best_prefix = 0.0
    for a in a_set:
        for l in l_set:
            if not a or not l or a == l:
                continue
            short, long = (a, l) if len(a) <= len(l) else (l, a)
            if long.startswith(short) and (len(long) - len(short)) <= 4:
                best_prefix = max(best_prefix, float(cfg["reading_prefix_sim"]))
    if best_prefix:
        return best_prefix
    if ar and lr:
        r = fuzz.ratio(ar, lr) / 100.0
        if r >= float(cfg["min_sim"]):
            return r * float(cfg["pinyin_fuzzy_scale"])
    return 0.0


def _sim_keys(
    ka: Tuple[str, str, str, str, Tuple[str, ...]],
    kl: Tuple[str, str, str, str, Tuple[str, ...]],
    cfg: Dict[str, Any],
) -> float:
    """单对匹配置信分 sim ∈ [0,1]；0 表示不可匹配。

    CJK 单元（type=han）依次尝试：字面 → 拼音（中文）→ 读音（日语，含多读音候选）→ 字面模糊；
    词单元（type=word）先判词形等价（walk/walking、don't/dont、seven/7），再走模糊阈值。
    """
    at, an, ap, ar, ac = ka
    lt, ln, lp, lr, lc = kl
    if at != lt or not an or not ln:
        return 0.0
    if an == ln:
        return float(cfg["han_exact_sim"]) if at == "han" else 1.0

    if at == "han":
        min_sim = float(cfg["min_sim"])
        scale = float(cfg["pinyin_fuzzy_scale"])
        if ap and lp:  # 中文：拼音相同即同音错字（星/心、在/再）
            if ap == lp:
                return float(cfg["han_pinyin_sim"])
            r = fuzz.ratio(ap, lp) / 100.0
            return r * scale if r >= min_sim else 0.0
        if ar or lr or ac or lc:  # 日语：读音相同/候选读音相同/读音前缀包含
            return _reading_match(ar, lr, ac, lc, cfg)
        r = fuzz.ratio(an, ln) / 100.0  # 谚文等无拼音/读音的字符：退回字面相似度
        return r * scale if r >= min_sim else 0.0

    if word_equivalent(an, ln):
        return float(cfg["word_stem_sim"])
    r = fuzz.ratio(an, ln) / 100.0
    return r if r >= float(cfg["word_sim_threshold"]) else 0.0


def similarity(asr_unit: Dict[str, Any], lyric_unit: Dict[str, Any], cfg: Dict[str, Any]) -> float:
    return _sim_keys(_unit_key(asr_unit), _unit_key(lyric_unit), _align_cfg(cfg))


def prob_weight(prob: Any, floor: float = 0.5) -> float:
    """低置信识别词的锚点权重略降：floor + (1-floor) * prob。"""
    try:
        p = float(prob)
    except (TypeError, ValueError):
        p = 1.0
    p = 0.0 if p < 0.0 else 1.0 if p > 1.0 else p
    return floor + (1.0 - floor) * p


def _ratio_matrix(a_strs: Sequence[str], b_strs: Sequence[str]) -> np.ndarray:
    """批量计算 fuzz.ratio(x, y) / 100.0（float64）。

    process.cdist 与逐对 fuzz.ratio 走同一 C++ 实现，float64 下逐位一致；
    仅在旧版 rapidfuzz 不支持 dtype 参数时回退到逐对计算。
    """
    na, nb = len(a_strs), len(b_strs)
    if na == 0 or nb == 0:
        return np.zeros((na, nb), dtype=np.float64)
    try:
        raw = process.cdist(
            list(a_strs), list(b_strs), scorer=fuzz.ratio, dtype=np.float64, workers=-1
        )
    except TypeError:  # pragma: no cover - rapidfuzz < 3.x 无 dtype 参数
        out = np.empty((na, nb), dtype=np.float64)
        for x, a in enumerate(a_strs):
            for y, b in enumerate(b_strs):
                out[x, y] = fuzz.ratio(a, b) / 100.0
        return out
    return raw / 100.0


def _vocab_pair(
    a_vals: Sequence[str], l_vals: Sequence[str]
) -> Tuple[Dict[str, int], np.ndarray, np.ndarray]:
    """左右字符串序列 → 共享词表（按首次出现编号，空串为 -1）与 id 数组。"""
    vocab: Dict[str, int] = {}
    out: List[np.ndarray] = []
    for vals in (a_vals, l_vals):
        ids = np.empty(len(vals), dtype=np.int64)
        for i, s in enumerate(vals):
            if not s:
                ids[i] = -1
                continue
            idx = vocab.get(s)
            if idx is None:
                idx = len(vocab)
                vocab[s] = idx
            ids[i] = idx
        out.append(ids)
    return vocab, out[0], out[1]


def _ratio_by_ids(vocab: Dict[str, int], ida: np.ndarray, idl: np.ndarray) -> np.ndarray:
    """按词表 id 展开相似度矩阵；空串（-1）对应全 0 的哨兵行列。"""
    words = list(vocab)
    v = len(words)
    ext = np.zeros((v + 1, v + 1), dtype=np.float64)
    if v:
        ext[:v, :v] = _ratio_matrix(words, words)
    ia = np.where(ida >= 0, ida, v)
    il = np.where(idl >= 0, idl, v)
    return ext[ia[:, None], il[None, :]]


def _han_block(
    a_keys: Sequence[Tuple[str, str, str, str, Tuple[str, ...]]],
    l_keys: Sequence[Tuple[str, str, str, str, Tuple[str, ...]]],
    cfg: Dict[str, Any],
) -> np.ndarray:
    """CJK 单元的相似度块：按语种分支一次性矢量/批量计算，结果与逐对 _sim_keys 逐位一致。"""
    ua, ul = len(a_keys), len(l_keys)
    block = np.zeros((ua, ul), dtype=np.float64)
    if ua == 0 or ul == 0:
        return block

    min_sim = float(cfg["min_sim"])
    scale = float(cfg["pinyin_fuzzy_scale"])
    norms_a = [k[1] for k in a_keys]
    norms_l = [k[1] for k in l_keys]
    valid = np.array([bool(s) for s in norms_a], dtype=bool)[:, None] & np.array(
        [bool(s) for s in norms_l], dtype=bool
    )[None, :]

    # 1) 中文：双方都有拼音 → 同音 0.9；否则拼音模糊（≥ min_sim 才保留并缩放）
    pin_vocab, pid_a, pid_l = _vocab_pair([k[2] for k in a_keys], [k[2] for k in l_keys])
    pin_mask = valid & (pid_a[:, None] >= 0) & (pid_l[None, :] >= 0)
    if pin_mask.any():
        r = _ratio_by_ids(pin_vocab, pid_a, pid_l)
        val = np.where(
            pid_a[:, None] == pid_l[None, :],
            float(cfg["han_pinyin_sim"]),
            np.where(r >= min_sim, r * scale, 0.0),
        )
        block[pin_mask] = val[pin_mask]

    # 2) 日语读音：主读音 → 候选读音 → 前缀包含 → 模糊
    read_a = [k[3] for k in a_keys]
    read_l = [k[3] for k in l_keys]
    cand_a = [k[4] for k in a_keys]
    cand_l = [k[4] for k in l_keys]
    # 与 _reading_match 同口径：有候选读音时只用候选集，否则退回主读音
    set_a = [tuple(c) if c else ((r,) if r else ()) for r, c in zip(read_a, cand_a)]
    set_l = [tuple(c) if c else ((r,) if r else ()) for r, c in zip(read_l, cand_l)]
    trig_a = np.array([bool(r) or bool(c) for r, c in zip(read_a, cand_a)], dtype=bool)
    trig_l = np.array([bool(r) or bool(c) for r, c in zip(read_l, cand_l)], dtype=bool)
    read_mask = valid & ~pin_mask & (trig_a[:, None] | trig_l[None, :])

    if read_mask.any():
        rvocab, rid_a, rid_l = _vocab_pair(read_a, read_l)
        r = _ratio_by_ids(rvocab, rid_a, rid_l)
        rval = np.where(r >= min_sim, r * scale, 0.0)

        # 候选读音词表 + 每行/每列包含的读音 id：把逐对双重循环变成稀疏外积标记
        avocab: Dict[str, int] = {}
        set_a_ids: List[set] = []
        set_l_ids: List[set] = []
        for ss in set_a:
            ids = set()
            for s in ss:
                if not s:
                    continue
                vid = avocab.get(s)
                if vid is None:
                    vid = len(avocab)
                    avocab[s] = vid
                ids.add(vid)
            set_a_ids.append(ids)
        for ss in set_l:
            ids = set()
            for s in ss:
                if not s:
                    continue
                vid = avocab.get(s)
                if vid is None:
                    vid = len(avocab)
                    avocab[s] = vid
                ids.add(vid)
            set_l_ids.append(ids)

        vcnt = len(avocab)
        rows_by_id: List[List[int]] = [[] for _ in range(vcnt)]
        cols_by_id: List[List[int]] = [[] for _ in range(vcnt)]
        for i, ids in enumerate(set_a_ids):
            for vid in ids:
                rows_by_id[vid].append(i)
        for j, ids in enumerate(set_l_ids):
            for vid in ids:
                cols_by_id[vid].append(j)
        # 预先转成 ndarray：稀疏外积标记直接广播索引，避免反复 np.ix_ 的校验开销
        rows_a = [np.array(r, dtype=np.intp) for r in rows_by_id]
        cols_a = [np.array(c, dtype=np.intp) for c in cols_by_id]

        cand = np.zeros((ua, ul), dtype=bool)
        for vid in range(vcnt):
            rows, cols = rows_a[vid], cols_a[vid]
            if len(rows) and len(cols):
                cand[rows[:, None], cols[None, :]] = True

        # 前缀包含（长度差 1..4）：对词表中每个串枚举其更短前缀建边（双向）
        pref = np.zeros((ua, ul), dtype=bool)
        for s, vid in avocab.items():
            for cut in range(max(1, len(s) - 4), len(s)):
                short = avocab.get(s[:cut])
                if short is None:
                    continue
                rows, cols = rows_a[vid], cols_a[short]
                if len(rows) and len(cols):
                    pref[rows[:, None], cols[None, :]] = True
                rows, cols = rows_a[short], cols_a[vid]
                if len(rows) and len(cols):
                    pref[rows[:, None], cols[None, :]] = True

        # 优先级：模糊 < 前缀 < 候选 < 主读音精确（与 _reading_match 的提前返回顺序一致）
        prefix_sim = float(cfg["reading_prefix_sim"])
        if prefix_sim != 0.0:
            rval = np.where(pref, prefix_sim, rval)
        rval = np.where(cand, float(cfg["reading_candidate_sim"]), rval)
        exact_read = (rid_a[:, None] >= 0) & (rid_a[:, None] == rid_l[None, :])
        rval = np.where(exact_read, float(cfg["reading_exact_sim"]), rval)
        block[read_mask] = rval[read_mask]

    # 3) 既无拼音也无读音（如谚文）→ 字面模糊
    lit_mask = valid & ~pin_mask & ~read_mask
    if lit_mask.any():
        r = _ratio_matrix(norms_a, norms_l)
        lval = np.where(r >= min_sim, r * scale, 0.0)
        block[lit_mask] = lval[lit_mask]

    # 4) 字面完全相同优先级最高（空规范形不参与）
    _, nid_a, nid_l = _vocab_pair(norms_a, norms_l)
    exact_norm = (nid_a[:, None] >= 0) & (nid_a[:, None] == nid_l[None, :])
    block[exact_norm] = float(cfg["han_exact_sim"])
    return block


def _word_block(
    a_keys: Sequence[Tuple[str, str, str, str, Tuple[str, ...]]],
    l_keys: Sequence[Tuple[str, str, str, str, Tuple[str, ...]]],
    cfg: Dict[str, Any],
) -> np.ndarray:
    """词单元相似度块：批量 ratio + 按词干/前缀索引标记等价对。"""
    ua, ul = len(a_keys), len(l_keys)
    block = np.zeros((ua, ul), dtype=np.float64)
    if ua == 0 or ul == 0:
        return block

    words_a = [k[1] for k in a_keys]
    words_l = [k[1] for k in l_keys]
    valid = np.array([bool(w) for w in words_a], dtype=bool)[:, None] & np.array(
        [bool(w) for w in words_l], dtype=bool
    )[None, :]

    r = _ratio_matrix(words_a, words_l)
    block = np.where(valid & (r >= float(cfg["word_sim_threshold"])), r, 0.0)

    # word_equivalent 等价对：按词干建索引，只标记命中对（不用逐对调用 Python 函数）
    stems_a = [stem_en(w) if w else "" for w in words_a]
    stems_l = [stem_en(w) if w else "" for w in words_l]
    l_by_stem: Dict[str, List[int]] = {}
    l_longer: Dict[str, List[int]] = {}  # 左词干是右词干的前缀（右更长 1..3）
    for j, (w, s) in enumerate(zip(words_l, stems_l)):
        if not w:
            continue
        l_by_stem.setdefault(s, []).append(j)
        for cut in range(max(4, len(s) - 3), len(s)):
            l_longer.setdefault(s[:cut], []).append(j)

    for i, (w, s) in enumerate(zip(words_a, stems_a)):
        if not w:
            continue
        matched: List[int] = []
        if len(s) >= 3:  # 词干相同
            matched.extend(l_by_stem.get(s, ()))
        matched.extend(l_by_stem.get(s + "e", ()))  # sa + "e" == sb
        if s.endswith("e"):  # sb + "e" == sa
            matched.extend(l_by_stem.get(s[:-1], ()))
        if len(s) >= 4:  # 短前缀派生（长度差 1..3），左右两种方向
            matched.extend(l_longer.get(s, ()))
            for cut in range(max(4, len(s) - 3), len(s)):
                matched.extend(l_by_stem.get(s[:cut], ()))
        if matched:
            block[i, matched] = float(cfg["word_stem_sim"])

    # 完全相同优先级最高（空词不参与）
    l_exact: Dict[str, List[int]] = {}
    for j, w in enumerate(words_l):
        if w:
            l_exact.setdefault(w, []).append(j)
    for i, w in enumerate(words_a):
        if w:
            js = l_exact.get(w)
            if js:
                block[i, js] = 1.0
    return block


def _index_runs(indices: Sequence[int]) -> List[Tuple[int, int, int]]:
    """升序唯一索引列表 → 连续段 [(起始值, 结束值, 段在列表中的偏移)]。"""
    runs: List[Tuple[int, int, int]] = []
    start = prev = indices[0]
    off = 0
    for pos in range(1, len(indices)):
        v = indices[pos]
        if v == prev + 1:
            prev = v
        else:
            runs.append((start, prev + 1, off))
            start = prev = v
            off = pos
    runs.append((start, prev + 1, off))
    return runs


def _fill_block(
    sim: np.ndarray, expanded: np.ndarray, ai: Sequence[int], li: Sequence[int]
) -> None:
    """把类型块写回完整相似度矩阵：索引连续段用切片拷贝，段过多才退回花式索引。"""
    aruns = _index_runs(ai)
    lruns = _index_runs(li)
    if len(aruns) * len(lruns) <= 16:
        for a0, a1, aoff in aruns:
            nrows = a1 - a0
            for l0, l1, loff in lruns:
                sim[a0:a1, l0:l1] = expanded[aoff : aoff + nrows, loff : loff + (l1 - l0)]
        return
    sim[np.ix_(np.asarray(ai, dtype=np.intp), np.asarray(li, dtype=np.intp))] = expanded


def build_sim_matrix(
    asr_units: Sequence[Dict[str, Any]], lyric_units: Sequence[Dict[str, Any]], cfg: Dict[str, Any]
) -> np.ndarray:
    """m×n 相似度矩阵。

    先在“唯一文本对”上按类型分块计算，再用索引展开，避免 m·n 次重复计算：
    ratio 批量走 rapidfuzz.process.cdist，拼音/读音/词形按词表与稀疏索引向量化，
    不再对唯一对逐个调用 _sim_keys。
    """
    acfg = _align_cfg(cfg)
    m, n = len(asr_units), len(lyric_units)
    sim = np.zeros((m, n), dtype=np.float64)
    a_keys = [_unit_key(u) for u in asr_units]
    l_keys = [_unit_key(u) for u in lyric_units]

    for unit_type in ("han", "word"):
        ai = [i for i, k in enumerate(a_keys) if k[0] == unit_type]
        li = [j for j, k in enumerate(l_keys) if k[0] == unit_type]
        if not ai or not li:
            continue
        a_uniq = list(dict.fromkeys(a_keys[i] for i in ai))
        l_uniq = list(dict.fromkeys(l_keys[j] for j in li))

        block = _han_block(a_uniq, l_uniq, acfg) if unit_type == "han" else _word_block(a_uniq, l_uniq, acfg)

        # 唯一键与单元一一对应时，首次出现顺序即索引顺序（恒等映射，免 gather）
        if len(a_uniq) == len(ai):
            expanded = block
        else:
            a_idx = {k: x for x, k in enumerate(a_uniq)}
            ua = np.array([a_idx[a_keys[i]] for i in ai], dtype=np.intp)
            expanded = block[ua]
        if len(l_uniq) != len(li):
            l_idx = {k: x for x, k in enumerate(l_uniq)}
            ul = np.array([l_idx[l_keys[j]] for j in li], dtype=np.intp)
            expanded = expanded[:, ul]

        if len(ai) == m and len(li) == n:
            return expanded  # 全部单元同类型：展开结果就是最终矩阵
        _fill_block(sim, expanded, ai, li)

    return sim


def align(
    asr_units: Sequence[Dict[str, Any]], lyric_units: Sequence[Dict[str, Any]], cfg: Dict[str, Any]
) -> Dict[str, Any]:
    """返回 {"pairs": [(i, j), ...]（升序保序）, "score": float}。

    按反对角线（d = i + j）推进的 NumPy 向量化实现，与逐格顺序 DP 逐位等价：
      * M[i,j] 只依赖对角线 d-2；D[i,j]、I[i,j] 只依赖 d-1；
      * 同一对角线上的单元互不依赖，整条一次性计算，逐元素运算顺序与顺序 DP 相同
        （因此浮点结果与平局选择完全一致，不是“数学等价但浮点有差”）；
      * 状态表只需保留相邻三条对角线（O(min(m,n)) 内存），回溯方向用 uint8
        全量表（3·(m+1)·(n+1) 字节）。
    """
    acfg = _align_cfg(cfg)
    m, n = len(asr_units), len(lyric_units)
    if m == 0 or n == 0:
        return {"pairs": [], "score": 0.0}

    sim = build_sim_matrix(asr_units, lyric_units, acfg)
    min_sim = float(acfg["min_sim"])
    gain = float(acfg["match_gain"])
    gap_open = float(acfg["gap_open"])
    gap_extend = float(acfg["gap_extend"])
    floor = float(acfg["prob_weight_floor"])
    deg_w = float(acfg.get("degenerate_weight", 0.25))
    pw = np.array(
        [
            prob_weight(u.get("prob", 1.0), floor) * (deg_w if u.get("degenerate") else 1.0)
            for u in asr_units
        ],
        dtype=np.float64,
    )

    # 预计算：位置偏置（j-1 列）与行优先扁平化的相似度矩阵
    bias_all = _POS_BIAS * np.arange(n, dtype=np.float64)
    sim_flat = np.ascontiguousarray(sim).reshape(-1)

    # 回溯方向表按对角线存储（第 d 项对应对角线 i+j=d 上的格子，索引为 i - lo_d）
    tbM_list: List[np.ndarray] = [np.zeros(1, dtype=np.uint8)]
    tbD_list: List[np.ndarray] = [np.zeros(1, dtype=np.uint8)]
    tbI_list: List[np.ndarray] = [np.zeros(1, dtype=np.uint8)]

    # 对角线 d=0：只有 (0,0)，M=0，D/I 不可达
    prev2 = None
    prev1 = (
        np.array([0.0], dtype=np.float64),
        np.array([NEG], dtype=np.float64),
        np.array([NEG], dtype=np.float64),
    )

    for d in range(1, m + n + 1):
        lo = d - n if d > n else 0
        hi = d if d < m else m
        length = hi - lo + 1
        cur = np.full((3, length), NEG, dtype=np.float64)
        Mcur, Dcur, Icur = cur[0], cur[1], cur[2]
        tb_row = np.zeros((3, length), dtype=np.uint8)
        tbM_row, tbD_row, tbI_row = tb_row[0], tb_row[1], tb_row[2]

        # 边界 (0, d)：开头连续跳过歌词字；边界 (d, 0)：开头连续跳过识别词
        if lo == 0:  # (0, d)，d >= 1，位于索引 0
            Icur[0] = gap_open + (d - 1) * gap_extend
            if d >= 2:
                tbI_row[0] = 2
        if hi == d:  # (d, 0)，d >= 1，位于最后一个索引
            Dcur[-1] = gap_open + (d - 1) * gap_extend
            if d >= 2:
                tbD_row[-1] = 1

        # 内部点：i >= 1 且 j >= 1（要求 d >= 2）
        in_lo = lo if lo > 1 else 1
        in_hi = hi if hi < d - 1 else d - 1
        if in_lo <= in_hi:
            count = in_hi - in_lo + 1
            i0 = in_lo - 1                 # i-1 的最小值
            ja0 = d - 2 - i0               # j-1 的最大值（随 i 递减）
            sl = slice(in_lo - lo, in_lo - lo + count)
            bias_vals = bias_all[ja0 - count + 1 : ja0 + 1][::-1]

            # ---- M：来自 d-2 的 (i-1, j-1)，平局优先 M > D > I
            lo2 = (d - 2) - n
            if lo2 < 0:
                lo2 = 0
            s2 = slice(i0 - lo2, i0 - lo2 + count)
            pM, pD, pI = prev2[0][s2], prev2[1][s2], prev2[2][s2]
            mD = np.maximum(pM, pD)
            bestM = np.maximum(mD, pI)
            srcM = np.where(pI > mD, 2, np.where(pD > pM, 1, 0))
            # sim 的反对角线在行优先扁平数组里是等差下标（步长 n-1），用步长切片读取
            if n > 1:
                flat0 = i0 * n + ja0
                s = sim_flat[flat0 : flat0 + count * (n - 1) : n - 1]
            else:
                s = sim_flat[i0 : i0 + count]
            ok = s >= min_sim
            val = bestM + gain * s * pw[i0 : i0 + count] - bias_vals
            Mcur[sl] = np.where(ok, val, NEG)
            tbM_row[sl] = np.where(ok, srcM, 0)

            # ---- D：来自 d-1 的 (i-1, j)，平局优先 M > D > I
            lo1 = (d - 1) - n
            if lo1 < 0:
                lo1 = 0
            sD = slice(i0 - lo1, i0 - lo1 + count)
            cM = prev1[0][sD] + gap_open
            cD = prev1[1][sD] + gap_extend
            cI = prev1[2][sD] + gap_open
            mD1 = np.maximum(cM, cD)
            Dcur[sl] = np.maximum(mD1, cI)
            tbD_row[sl] = np.where(cI > mD1, 2, np.where(cD > cM, 1, 0))

            # ---- I：来自 d-1 的 (i, j-1)，平局优先 M 新开 > I 延续 > D 新开
            sI = slice(in_lo - lo1, in_lo - lo1 + count)
            cM2 = prev1[0][sI] + gap_open
            cI2 = prev1[2][sI] + gap_extend
            cD2 = prev1[1][sI] + gap_open
            mI = np.maximum(cM2, cI2)
            Icur[sl] = np.maximum(mI, cD2)
            tbI_row[sl] = np.where(cD2 > mI, 1, np.where(cI2 > cM2, 2, 0))

        tbM_list.append(tbM_row)
        tbD_list.append(tbD_row)
        tbI_list.append(tbI_row)
        prev2, prev1 = prev1, (Mcur, Dcur, Icur)

    # 对角线 d=m+n 只有终点 (m, n)
    Mf, Df, If = prev1[0][0], prev1[1][0], prev1[2][0]
    if Mf >= Df and Mf >= If:
        score, state = Mf, 0
    elif Df >= If:
        score, state = Df, 1
    else:
        score, state = If, 2

    pairs: List[Tuple[int, int]] = []
    i, j = m, n
    while i > 0 or j > 0:
        if i == 0:
            state = 2
        elif j == 0:
            state = 1
        d = i + j
        lo = d - n if d > n else 0
        if state == 0:
            src = int(tbM_list[d][i - lo])
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
            state = src
        elif state == 1:
            src = int(tbD_list[d][i - lo])
            i -= 1
            state = src
        else:
            src = int(tbI_list[d][i - lo])
            j -= 1
            state = src
    pairs.reverse()

    return {"pairs": pairs, "score": float(score)}


def assign_times(
    asr_units: Sequence[Dict[str, Any]],
    lyric_units: Sequence[Dict[str, Any]],
    pairs: Sequence[Tuple[int, int]],
    duration: float,
    cfg: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """锚点取 ASR 时间；未匹配单元在相邻锚点间线性插值，首尾外推并截断。

    返回与 lyric_units 等长的列表，每项是歌词单元 + start/end/source/sim/prob/asr_idx。
    """
    acfg = _align_cfg(cfg)
    n = len(lyric_units)
    out: List[Dict[str, Any]] = []
    for u in lyric_units:
        d = dict(u)
        d.update(
            {"start": 0.0, "end": 0.0, "source": "interp", "sim": 0.0, "prob": 0.0, "asr_idx": None}
        )
        out.append(d)

    anchors: List[int] = []
    for i, j in pairs:
        a = asr_units[i]
        s = float(a.get("start", 0.0) or 0.0)
        e = max(float(a.get("end", s) or s), s)
        out[j].update(
            {
                "start": s,
                "end": e,
                "source": "anchor",
                "sim": round(similarity(a, lyric_units[j], acfg), 4),
                "prob": round(float(a.get("prob", 1.0) or 0.0), 4),
                "asr_idx": i,
                "degenerate": bool(a.get("degenerate", False)),
            }
        )
        anchors.append(j)
    anchors.sort()

    if not anchors:  # 一个锚点都没有：整首均匀铺开（后续会被标 CHECK）
        step = (duration / n) if n else 0.0
        for j in range(n):
            out[j]["start"] = j * step
            out[j]["end"] = (j + 1) * step
        return out

    durations = [out[j]["end"] - out[j]["start"] for j in anchors]
    avg = (sum(durations) / len(durations)) if durations else 0.0
    if avg <= 0.0:
        avg = 0.3
    avg = min(max(avg, 0.05), 1.5)  # 每字平均时长，用于首尾外推

    # 第一个锚点之前：按每字平均时长回推，截断到 >= 0
    first_j = anchors[0]
    if first_j > 0:
        t_first = out[first_j]["start"]
        for offset in range(1, first_j + 1):
            j = first_j - offset
            end = t_first - (offset - 1) * avg
            start = end - avg
            out[j]["start"] = max(0.0, start)
            out[j]["end"] = max(0.0, end)

    # 相邻锚点之间：夹着的 k 个未匹配单元线性分布在 [左锚点结束, 右锚点开始]
    for ja, jb in zip(anchors, anchors[1:]):
        gap = jb - ja - 1
        if gap <= 0:
            continue
        t0 = out[ja]["end"]
        t1 = out[jb]["start"]
        if t1 <= t0:  # 锚点时间重叠/倒挂：退回到左锚点起点
            t0 = out[ja]["start"]
            t1 = max(out[jb]["start"], t0)
        span = max(t1 - t0, 0.0)
        step = span / gap
        for idx in range(gap):
            j = ja + 1 + idx
            out[j]["start"] = t0 + idx * step
            out[j]["end"] = t0 + (idx + 1) * step

    # 最后一个锚点之后：按每字平均时长前推，不超过音频总时长
    last_j = anchors[-1]
    if last_j < n - 1:
        t_last = out[last_j]["end"]
        for offset in range(1, n - last_j):
            j = last_j + offset
            start = t_last + (offset - 1) * avg
            end = start + avg
            out[j]["start"] = min(start, duration)
            out[j]["end"] = min(end, duration)

    return out
