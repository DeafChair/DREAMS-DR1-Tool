# -*- coding: utf-8 -*-
r"""deblending：逐帧回归扣除 PSF 邻居的泄漏，给出**校正后的振幅**。


blend.py 干的事是**二值标注**：PSF 重叠 + 逐帧残差相关 r>=0.60 ⇒ 判伴星 'S'，
上报时丢掉。它的 corr_min=0.60 这条线来自真混源实测 0.66–0.73、非同源 0.22–0.40。

    逐帧相关 r  p10 0.61 / p50 0.72 / p90 0.87
    amp_s/amp_p  p50 2.48        ← 伴条振幅反而比主条大 2.5 倍，典型泄漏放大
**83.9% 是同一份差分信号**（用主条周期折伴条，波形同相）。

两个后果，一个都没被处理：
  ① r 落在 0.40–0.60 之间的候选被 blend.py 判为"不是混源"，
     它们的光变里仍混着可观的邻居信号，却以**未校正的振幅**上报
     ⇒ 振幅系统性虚高，类型判断（BLAP/HDS/DSCT 全靠振幅）跟着错。
  ② 反过来，r 很高但周期独立的那一小撮，可能是两个真源，
     被一刀切成 'S' 丢掉 ⇒ 少报一个发现。

━━━ 本模块做什么 ━━━

对每条候选 i，找到 PSF 内的邻居 j，用共同帧做最小二乘：
    y_i(t) = α_ij · y_j(t) + c + e(t)
α 显著（t >= t_min）就把 α·y_j 从 y_i 里扣掉，再重算 20 箱中位峰谷。
多邻居时按 α·std(y_j) 从大到小依次扣。

输出（每条候选）：
    leak_n        参与扣除的邻居数
    leak_alpha    最大的泄漏系数
    leak_t        它的 t 统计量
    leak_frac     泄漏占总方差的比（0=干净，1=几乎全是邻居）
    amp_corr      扣除泄漏后的 20 箱峰谷振幅（mag）
    leak_verdict  CLEAN / LEAKY / DOMINATED

    DOMINATED（leak_frac >= 0.80）的含义要读清楚：**这条候选不是独立变星**，
    它的"周期与振幅"基本是邻居的镜像。不是不能说它是变星，而是说
    这个信号属于邻居，报两次等于把一个发现记两遍。

宪法不变（铁律 1：不剔源，只排队）：只写标注，一条不删。取舍留给上报链决定。

━━━ 与 epoch / half_period 的关系 ━━━
三者都是"只标注不取舍"，但只有本模块**改了振幅的数值口径**。
所以 amp_corr 必须与 amp 并存，不许覆盖 —— 老结论要能复现。
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from . import contracts as K

LEAK_COLS = ('leak_n', 'leak_alpha', 'leak_t', 'leak_frac', 'amp_corr',
             'leak_verdict')


# 铁律：档案身份永远用 global_id；这里判的是"两条**记录**是不是同一个物理目标"。
#

#   `report_gate.merge_same_target` 只认 0.6″ 一个数，而这一个数同时管两件
#   方向相反的事：
#     · 同一个源聚不到一起 —— 同星的两条记录角距略 >0.6″ 就并不到一起；
#     · 不同源聚成一个   —— 两颗真星 <0.6″ 就被硬并成一条。
#   阈值调大第一个好、第二个坏；调小反过来。**纯角距无解**。
#
# 正解是把身份判据下沉到有逐帧光变的块级，角距只做初筛：
#   同一份差分信号（同星被 group 分解成多条 entry）⇒ 折叠波形必然同相；
#   两颗真星 ⇒ 各走各的周期/相位。
# 角距因此可以放宽到 PSF 全宽（2.3″），由"是否同相"来把关，不会误并。
TGT_COLS = ('tgt_role', 'tgt_of', 'tgt_sep', 'tgt_phase', 'tgt_r')


# 试过三条路，全被实测否掉，别重走：
#
# ① 纯角距 0.6″（现状）—— 一个阈值同时管两件方向相反的事：
#      同星两条记录略 >0.6″ ⇒ 聚不到一起；两颗真星 <0.6″ ⇒ 硬并成一条。
#   调大第一个好第二个坏，数学上无解。
#
# ② 相关系数 r 当二分判据 —— 错。3 块 1,180 对的 r 分布**单峰、单调递增、
#   无谷底**（0.4–0.5:128, 0.6–0.7:131, 0.8–0.9:231, 0.9–1.0:250）。
#   它分不开"同一份信号"与"邻居泄漏"——两者在 r 上是连续的。
#
# ③ 扣掉锚之后看残差是否为平 —— 方向对，但**在暗端没有分辨力**：
#      必然同源组(相位对齐且 r>=0.90, 234 对) 残差中位 0.128 mag
#      必然独立组(r<0.50,            243 对) 残差中位 0.116 mag
#   分离度 0.91×，同源组甚至更大。根因：单点误差 0.05 mag，20 箱噪声就 0.1 mag，
#   真实信号全埋在噪声里 —— 与 half_period 判据失效同一个病根。
#
# 结论：**在 DREAMS 的暗端，从逐帧光变上区分"同源重复"与"两个真源"做不到。**
# 所以本模块不做判定，只做两件事：
#   · 把 PSF 全宽（2.30″）内的记录归成"角距簇"（这是事实，不是推断）；
#   · 簇内标明谁是代表、各成员离代表多远、以及 r/相位差（供人参考，不参与决策）。
# 归成一条还是各报各的，交给上报层与人判 —— 符合铁律 1「不剔源，只排队」。
TGT_RAD_ARCSEC = K.BLEND_RAD_FWHM * K.BLEND_FWHM_ARCSEC   # 2.30″（PSF 全宽）
TGT_DPHASE = 0.10        # 相位对齐容差（仅用于填 tgt_phase 参考值）
TGT_MIN_BINS = 12        # 相位相关至少要有这么多有效箱


def _fold_med(t_sec, y, p_min, nb=K.AMP_NBINS):
    """按给定周期折 nb 箱取中位。返回 (曲线, 峰谷)。"""
    if not (np.isfinite(p_min) and p_min > 0):
        return None, np.nan
    ph = (t_sec / (p_min * 60.0)) % 1.0
    idx = np.minimum((ph * nb).astype(int), nb - 1)
    cnt = np.bincount(idx, minlength=nb)
    s = np.bincount(idx, weights=np.where(np.isfinite(y), y, 0.0), minlength=nb)
    med = np.full(nb, np.nan)
    ok = cnt >= 2
    med[ok] = s[ok] / cnt[ok]
    if ok.sum() < nb * 0.6:
        return med, np.nan
    v = med[ok]
    return med, (float(np.nanmax(v) - np.nanmin(v)) if len(v) else np.nan)


def _phase_shift(c1, c2):
    """两组箱曲线的最佳循环位移（周期为单位）与位移后的相关。"""
    m = np.isfinite(c1) & np.isfinite(c2)
    if int(m.sum()) < TGT_MIN_BINS:
        return np.nan, np.nan
    a = np.where(m, c1, np.nan)
    b = np.where(m, c2, np.nan)
    a = a - np.nanmean(a)
    b = b - np.nanmean(b)
    if np.nanstd(a) < 1e-9 or np.nanstd(b) < 1e-9:
        return np.nan, np.nan
    best_r, best_s = -2.0, 0
    for s in range(K.AMP_NBINS):
        bs = np.roll(b, s)
        mm = np.isfinite(a) & np.isfinite(bs)
        if int(mm.sum()) < TGT_MIN_BINS:
            continue
        r = float(np.corrcoef(a[mm], bs[mm])[0, 1])
        if r > best_r:
            best_r, best_s = r, s
    return best_s / float(K.AMP_NBINS), best_r

MIN_COMMON = K.BLEND_MIN_FRAMES      # 30 帧，与 blend.py 同一门槛，别再新造
ALPHA_MIN = 0.15                     # 回归系数下限：低于它算噪声，不扣
T_MIN = 4.0                          # α 的显著性下限
FRAC_LEAKY = 0.25                    # 泄漏方差占比 >= 这值 → LEAKY
FRAC_DOMINATED = 0.80                # >= 这值 → DOMINATED（信号属于邻居）
MAX_NB = 4                           # 最多扣几个邻居（再多的边际收益低于引入的噪声）


# ──────────────────────────────────────────────────────────────────
def _xyz(ra, dec):
    r, d = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)])


def resid_series(block, k):
    """逐帧 mag 残差（减自身中位），NaN = 该帧无点。与 blend.resid_series 同口径。"""
    o = block.obs_of(int(k))
    if len(o) == 0:
        return None
    fb = block.meta['flux_base'][int(k)]
    if not np.isfinite(fb):
        return None
    flux = fb - o['flux_diff'].astype(np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        mag = block.mag_zero - 2.5 * np.log10(flux)
    ok = np.isfinite(mag)
    if ok.sum() < MIN_COMMON:
        return None
    arr = np.full(block.n_frame, np.nan)
    arr[o['image_idx'][ok]] = mag[ok] - float(np.median(mag[ok]))
    return arr


def regress(yi, yj):
    """y_i = α·y_j + c + e。返回 (alpha, t, frac)。

    frac = 泄漏解释掉的方差比 = α²·var(y_j) / var(y_i)，截到 [0,1]。
    ★ 用共同有限帧，且要求 y_j 本身有方差：常数邻居扣不出任何东西。
    """
    m = np.isfinite(yi) & np.isfinite(yj)
    n = int(m.sum())
    if n < MIN_COMMON:
        return np.nan, np.nan, np.nan
    a, b = yi[m], yj[m]
    vb = float(np.var(b))
    va = float(np.var(a))
    if vb < 1e-12 or va < 1e-12:
        return np.nan, np.nan, np.nan
    alpha = float(np.cov(a, b, bias=True)[0, 1] / vb)
    resid = a - alpha * b
    dof = max(n - 2, 1)
    s2 = float(np.sum(resid ** 2)) / dof
    se = np.sqrt(max(s2 / (vb * n), 1e-30))
    t = alpha / se if se > 0 else np.nan
    frac = float(np.clip(alpha * alpha * vb / va, 0.0, 1.0))
    return alpha, float(t), frac


def fold_amp(t_sec, y, p_min, nbins=K.AMP_NBINS):
    """20 箱中位峰谷（C4 口径，绝不用 p95-p5）。y 里 NaN 表示该帧无点。

    ★ K.amp_binned 返回的是 (峰谷, 实际用到的箱数) 二元组，不是标量 ——
      period._amp_from_matrix 也是这么解的。这里必须拆开，否则会把 tuple
      当数值往下传。
    """
    if not (np.isfinite(p_min) and p_min > 0):
        return np.nan
    m = np.isfinite(y)
    if int(m.sum()) < K.AMP_NBINS:
        return np.nan
    amp, _nb = K.amp_binned(t_sec[m], y[m], p_min)
    return float(amp) if np.isfinite(amp) else np.nan


# ──────────────────────────────────────────────────────────────────
def annotate(block, rows, rad_arcsec=None, alpha_min=ALPHA_MIN, t_min=T_MIN,
             max_nb=MAX_NB, verbose=False):
    """给候选 rows 原地写 LEAK_COLS，返回 rows。

      同一颗星在 S/M/L/X 四段各有一条候选，它们的逐帧残差是**同一条序列**。
      若按候选建 KD 树，距离 0 的配对会把这两条互相当邻居，
      回归变成 regress(y, y) ⇒ α=1.0、t=1e15、frac=1.0、扣完只剩零。
      实测第一版就这样：567 条里 401 条 DOMINATED，全是自扣自。
      正确顺序：星 → 去重 → 在星上找邻居 → 星上扣一次 →
      每条候选再用**自己的 P_min**去折那条已经干净的残差。
    """
    if not rows:
        return rows

    def _write_clean(r):
        r.update(leak_n=0, leak_alpha=None, leak_t=None, leak_frac=0.0,
                 amp_corr=r.get('amp'), leak_verdict='CLEAN')

    rad = (rad_arcsec if rad_arcsec is not None
           else K.BLEND_RAD_FWHM * K.BLEND_FWHM_ARCSEC)
    chord = 2 * np.sin(np.radians(rad / 3600.0) / 2)
    ts = block._t()

    sid2k = {int(s): i for i, s in enumerate(block.star_ids)}
    sid_rows = {}
    sid_k = {}
    for i, r in enumerate(rows):
        sid = int(r['star_id'])
        k = sid2k.get(sid)
        if k is None:
            continue
        sid_rows.setdefault(sid, []).append(i)
        sid_k[sid] = k
    sids = list(sid_k)
    if len(sids) < 2:
        for r in rows:
            _write_clean(r)
        return rows

    ra = np.array([block.ra[sid_k[s]] for s in sids], float)
    dec = np.array([block.dec[sid_k[s]] for s in sids], float)
    ok = np.isfinite(ra) & np.isfinite(dec)
    P = np.zeros((len(sids), 3))
    P[ok] = _xyz(ra[ok], dec[ok])
    idmap = np.where(ok)[0]

    nbrs = {j: [] for j in range(len(sids))}
    if idmap.size >= 2:
        for a, b in cKDTree(P[ok]).query_pairs(chord, output_type='ndarray'):
            ia, ib = int(idmap[a]), int(idmap[b])
            if ia != ib:                    # 索引已保证不同 star，双保险
                nbrs[ia].append(ib)
                nbrs[ib].append(ia)

    cache = {}

    def series(j):
        if j not in cache:
            cache[j] = resid_series(block, sid_k[sids[j]])
        return cache[j]

    # ── 星层面：扣一次泄漏 ──
    clean = {}
    n_leaky = n_dom = 0
    for j, sid in enumerate(sids):
        y = series(j)
        if y is None or not nbrs[j]:
            clean[sid] = (y, 0, None, None, 0.0, 'CLEAN')
            continue
        scored = []
        for jn in nbrs[j]:
            yn = series(jn)
            if yn is None:
                continue
            a0, t0, f0 = regress(y, yn)
            if not (np.isfinite(a0) and abs(a0) >= alpha_min and t0 >= t_min):
                continue
            scored.append((abs(a0) * float(np.nanstd(yn)), jn, a0, t0, f0))
        if not scored:
            clean[sid] = (y, 0, None, None, 0.0, 'CLEAN')
            continue
        scored.sort(key=lambda x: -x[0])
        resid = y.copy()
        used = 0
        a_max = t_max = f_sum = 0.0
        for _, jn, _a0, _t0, _f0 in scored[:max_nb]:
            yn = series(jn)
            a, t, f = regress(resid, yn)     # 在已扣过的残差上重估
            if not (np.isfinite(a) and abs(a) >= alpha_min and t >= t_min):
                continue
            resid = resid - a * yn
            used += 1
            if abs(a) >= abs(a_max):
                a_max, t_max = a, t
            f_sum = min(f_sum + f, 1.0)
        if used == 0:
            clean[sid] = (y, 0, None, None, 0.0, 'CLEAN')
            continue
        verdict = ('DOMINATED' if f_sum >= FRAC_DOMINATED
                   else 'LEAKY' if f_sum >= FRAC_LEAKY else 'CLEAN')
        n_leaky += int(verdict != 'CLEAN')
        n_dom += int(verdict == 'DOMINATED')
        clean[sid] = (resid, used, a_max, t_max, f_sum, verdict)

    # ── 候选层面：每条候选用自己的 P_min 折已干净的残差 ──
    for sid, ridx in sid_rows.items():
        resid, used, a_max, t_max, f_sum, verdict = clean[sid]
        for i in ridx:
            r = rows[i]
            if used == 0 or resid is None:
                r.update(leak_n=0, leak_alpha=None, leak_t=None, leak_frac=0.0,
                         amp_corr=r.get('amp'), leak_verdict='CLEAN')
                continue
            amp_corr = fold_amp(ts, resid, r.get('P_min'))
            r.update(leak_n=int(used),
                     leak_alpha=round(float(a_max), 4),
                     leak_t=round(float(min(t_max, 1e6)), 1),
                     leak_frac=round(float(f_sum), 4),
                     amp_corr=(float(amp_corr) if np.isfinite(amp_corr) else None),
                     leak_verdict=verdict)

    if verbose:
        print(f'  泄漏扣除: 星 {len(sids)} / 有邻居 {sum(1 for v in nbrs.values() if v)}'
              f' / 标 LEAKY+ {n_leaky} / DOMINATED {n_dom}')
    return rows


def summarize(rows):
    from collections import Counter
    return dict(n=len(rows),
                verdict=Counter(r.get('leak_verdict') for r in rows),
                amp_inflated=sum(
                    1 for r in rows
                    if r.get('amp_corr') and r.get('amp') and r['amp'] > 0
                    and r['amp'] / r['amp_corr'] >= 1.5))


# ══════════════════════════════════════════════════════════════════
# 同一物理目标的裁决（替代纯角距归并）
# ══════════════════════════════════════════════════════════════════
def same_target(block, rows, rad_arcsec=None, verbose=False):
    """把 PSF 全宽内的候选记录归成"角距簇"，标出代表与成员，**不判真假**。

      纯角距无解（一个阈值管两件相反的事）；相关系数 r 单峰无谷底（分不开
      同一信号与泄漏）；"扣掉锚看残差是否为平"在暗端没有分辨力（同源组 0.128
      mag vs 独立组 0.116 mag）。**在 DREAMS 暗端，从光变上判不了这件事。**

    所以这里只输出**事实**，不输出**结论**：
      tgt_role  'P' 簇内最亮（代表） / 'MATE' 簇内其余（关系未知的邻居）
      tgt_of    同簇代表的 star_id
      tgt_sep   到代表的角距（arcsec）
      tgt_phase / tgt_r  用代表周期折出来的相位差与相关，**仅供参考，不参与任何取舍**

    这样两个方向都不再丢信息：
      · 同一个源聚不到一起 —— 现在两条都在同一簇里，tgt_sep 直接写明它们多近；
      · 不同源被硬并成一个 —— 不再硬并，两条都在，各自留着 star_id 与光变。
    报一条还是两条，交给人判（铁律 1：不剔源，只排队）。

    ★ 只写标注，不删不并任何行。
    ★ 同一 star_id 的多段候选（S/M/L/X）天然同簇，不参与裁决。
    """
    if not rows:
        return rows

    def _w(r, **kw):
        r.update(**kw)

    rad = rad_arcsec if rad_arcsec is not None else TGT_RAD_ARCSEC
    chord = 2 * np.sin(np.radians(rad / 3600.0) / 2)
    ts = block._t()

    sid2k = {int(s): i for i, s in enumerate(block.star_ids)}
    sid_rows, sid_k = {}, {}
    for i, r in enumerate(rows):
        sid = int(r['star_id'])
        k = sid2k.get(sid)
        if k is None:
            continue
        sid_rows.setdefault(sid, []).append(i)
        sid_k[sid] = k
    sids = list(sid_k)
    if len(sids) < 2:
        for r in rows:
            _w(r, tgt_role='P', tgt_of=int(r['star_id']), tgt_sep=0.0,
               tgt_phase=None, tgt_r=None)
        return rows

    ra = np.array([block.ra[sid_k[s]] for s in sids], float)
    dec = np.array([block.dec[sid_k[s]] for s in sids], float)
    ok = np.isfinite(ra) & np.isfinite(dec)
    P = np.zeros((len(sids), 3))
    P[ok] = _xyz(ra[ok], dec[ok])
    idmap = np.where(ok)[0]

    parent = list(range(len(sids)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra_, rb_ = find(a), find(b)
        if ra_ != rb_:
            parent[rb_] = ra_

    if idmap.size >= 2:
        for a, b in cKDTree(P[ok]).query_pairs(chord, output_type='ndarray'):
            union(int(idmap[a]), int(idmap[b]))

    groups = {}
    for j in range(len(sids)):
        groups.setdefault(find(j), []).append(j)

    # 只对**多星簇**算参考用的 r/相位（单星簇没必要花时间）
    def _ref(prim, sid):
        """用代表的周期折两条，给参考值。失败返回 (None, None)。"""
        try:
            y_p = resid_series(block, sid_k[prim])
            y_s = resid_series(block, sid_k[sid])
            if y_p is None or y_s is None:
                return None, None
            cand = [rows[i] for i in sid_rows[prim]]
            p = max(cand, key=lambda x: ((x.get('power') or 0),
                                         (x.get('snr_in') or 0))).get('P_min')
            if not (p and np.isfinite(p) and p > 0):
                return None, None
            c1, _ = _fold_med(ts, y_p, p)
            c2, _ = _fold_med(ts, y_s, p)
            if c1 is None or c2 is None:
                return None, None
            dph, rr = _phase_shift(c1, c2)
            return (float(dph) if np.isfinite(dph) else None,
                    float(rr) if np.isfinite(rr) else None)
        except Exception:
            return None, None

    n_multi = 0
    n_mate = 0
    for root, members in groups.items():
        if len(members) > 1:
            n_multi += 1

        def _fbm(j):
            fb = block.meta['flux_base'][sid_k[sids[j]]]
            return float(fb) if np.isfinite(fb) else -1.0
        prim = max(members, key=_fbm) if len(members) > 1 else members[0]
        s_prim = sids[prim]
        P_prim = P[prim]
        for j in members:
            sid = sids[j]
            if j == prim:
                vals = dict(tgt_role='P', tgt_of=sid, tgt_sep=0.0,
                            tgt_phase=None, tgt_r=None)
            else:
                d = float(np.linalg.norm(P[j] - P_prim))
                sep = 2 * np.degrees(np.arcsin(min(d / 2.0, 1.0))) * 3600.0
                dph, rr = _ref(s_prim, sid)
                vals = dict(tgt_role='MATE', tgt_of=s_prim,
                            tgt_sep=round(float(sep), 3),
                            tgt_phase=(round(dph, 4) if dph is not None else None),
                            tgt_r=(round(rr, 3) if rr is not None else None))
                n_mate += 1
            for i in sid_rows[sid]:
                _w(rows[i], **vals)

    if verbose:
        from collections import Counter
        c = Counter(r.get('tgt_role') for r in rows)
        print(f'  角距簇({rad:.2f}″): 星 {len(sids)} / 多星簇 {n_multi} / '
              f'成员 {n_mate} 条 / {dict(c)}')
    return rows
