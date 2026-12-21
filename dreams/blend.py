# -*- coding: utf-8 -*-
"""混源标注：一颗星在 PSF 内被别的星重复测到时，只让最亮那条当代表。

  · 同一颗星跨 D01/D02 两 stamp 的坐标差 p50=0.101″ / p90=0.211″ / max=0.263″(=1 pix)
    ⇒ 坐标是准的，角距阈值不该拿来容错
  · PSF FWHM 中位 4.37 pix = 1.150″（p95 1.77″）
  · 银心块 D02.S13.0602：1.0″ 内 95.3% 的星都有邻居（p50=3），1.5″ 内 99.8%（p50=7）
    ⇒ 任何纯角距阈值在银心都是全体命中，"有邻居"根本不等于混源

真混源的物理特征：**同一份差分残差被两个 PSF 拟合窗口各拟一次**，所以逐帧光变同步。
实测（同块，逐帧残差 Pearson）：
    真混源 2997↔9893 = +0.73    17574↔3132 = +0.66
    非同源 9769↔2997 = +0.22    9769↔17574 = +0.36    9769↔17595 = +0.40
★ 反例警戒：9769 与 2997 的**折叠曲线**相关 r=0.96，但逐帧只有 0.22。
  折叠形状相似 ≠ 同一份残差。混源判据只能用逐帧相关，绝不能用折叠曲线相关。

两层结构（别混在一起）：
  第一层 同 star_id 的多段候选（S/M/L/X）= 同一个 entry 被分了多段 → 归一个"星节点"
  第二层 不同 star_id 且 PSF 重叠 + 逐帧同步 = 真混源 → 归一个"混源簇"

宪法：不剔源。全部留在 cand 表，靠 blend_role 决定上报时取哪条。
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from . import contracts as K

BLEND_COLS = ('blend_n', 'blend_role', 'blend_of', 'blend_sep',
              'blend_r', 'blend_dflux')


# ──────────────────────────────────────────────────────────────────
def _xyz(ra, dec):
    r, d = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)])


def _sep_arcsec(c1, c2):
    d = float(np.clip(np.linalg.norm(np.asarray(c1) - np.asarray(c2)), 0.0, 2.0))
    return float(2.0 * np.degrees(np.arcsin(d / 2.0)) * 3600.0)


def resid_series(block, k):
    """该星逐帧 mag 残差（减自身中位）。不过滤质量：混源是仪器层面的。"""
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
    if ok.sum() < K.BLEND_MIN_FRAMES:
        return None
    med = float(np.median(mag[ok]))
    arr = np.full(block.n_frame, np.nan)
    arr[o['image_idx'][ok]] = mag[ok] - med
    return arr


def _corr(a, b, min_n=None):
    if a is None or b is None:
        return np.nan
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < (min_n or K.BLEND_MIN_FRAMES):
        return np.nan
    sa, sb = a[m], b[m]
    if sa.std() < 1e-9 or sb.std() < 1e-9:
        return np.nan
    return float(np.corrcoef(sa, sb)[0, 1])


# ──────────────────────────────────────────────────────────────────
def annotate(block, rows, rad_arcsec=None, corr_min=None, verbose=False):
    """给候选 rows 原地写 BLEND_COLS 六个字段，返回 rows。

    · 同一 star_id 的多段候选拿到完全相同的 blend_*（它们本来就是同一个 entry）
    · blend_n   = 混源簇内**不同 star_id** 的个数（不是条数）
    · blend_of  = 簇主条目的 star_id
    · blend_role= 'P' 主 / 'S' 伴（PSF 重叠且逐帧同步）
    """
    if not rows:
        return rows
    rad = (rad_arcsec if rad_arcsec is not None
           else K.BLEND_RAD_FWHM * K.BLEND_FWHM_ARCSEC)
    corr_min = corr_min if corr_min is not None else K.BLEND_CORR_MIN
    chord = 2 * np.sin(np.radians(rad / 3600.0) / 2)

    sid2k = {int(s): i for i, s in enumerate(block.star_ids)}

    # ── 第一层：按 star_id 归星节点 ──
    by_sid = {}
    for i, r in enumerate(rows):
        by_sid.setdefault(int(r['star_id']), []).append(i)
    sids = list(by_sid)
    m = len(sids)
    ra = np.full(m, np.nan)
    dec = np.full(m, np.nan)
    fb = np.full(m, np.nan)
    for j, sid in enumerate(sids):
        k = sid2k.get(sid)
        if k is None:
            continue
        ra[j] = block.ra[k]
        dec[j] = block.dec[k]
        fb[j] = block.meta['flux_base'][k]
        for i in by_sid[sid]:
            if rows[i].get('ra') is None and np.isfinite(ra[j]):
                rows[i]['ra'] = float(ra[j])
            if rows[i].get('dec') is None and np.isfinite(dec[j]):
                rows[i]['dec'] = float(dec[j])

    ok = np.isfinite(ra) & np.isfinite(dec)
    P = np.zeros((m, 3))
    P[ok] = _xyz(ra[ok], dec[ok])
    idmap = np.where(ok)[0]
    pair = (cKDTree(P[ok]).query_pairs(chord, output_type='ndarray')
            if idmap.size else np.zeros((0, 2), int))

    cache = {}

    def series(j):
        if j not in cache:
            cache[j] = resid_series(block, sid2k.get(sids[j], -1))
        return cache[j]

    parent = list(range(m))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra_, rb_ = find(a), find(b)
        if ra_ != rb_:
            parent[rb_] = ra_

    edges = {}
    for a, b in pair:
        i, j = int(idmap[a]), int(idmap[b])
        r = _corr(series(i), series(j))
        sep = _sep_arcsec(P[i], P[j])
        edges[(i, j)] = edges[(j, i)] = (r, sep)
        if np.isfinite(r) and r >= corr_min:
            union(i, j)

    groups = {}
    for j in range(m):
        groups.setdefault(find(j), []).append(j)

    # ── 写回每条候选 ──
    for root, members in groups.items():
        prim = max(members, key=lambda j: fb[j] if np.isfinite(fb[j]) else -1)
        dpri = np.nan
        if np.isfinite(fb[prim]):
            dpri = max((abs(rows[i].get('amp') or 0) for i in by_sid[sids[prim]]),
                       default=0.0) * fb[prim]
        for j in members:
            sid = sids[j]
            if j == prim:
                vals = dict(blend_n=len(members), blend_role='P', blend_of=sid,
                            blend_sep=0.0, blend_r=None, blend_dflux=None)
            else:
                r, sep = edges.get((j, prim), (np.nan, _sep_arcsec(P[j], P[prim])))
                dj = (max((abs(rows[i].get('amp') or 0) for i in by_sid[sid]), default=0.0)
                      * fb[j]) if np.isfinite(fb[j]) else np.nan
                ratio = (dj / dpri) if (np.isfinite(dj) and np.isfinite(dpri)
                                        and dpri > 0) else np.nan
                vals = dict(blend_n=len(members), blend_role='S', blend_of=int(sids[prim]),
                            blend_sep=round(float(sep), 3),
                            blend_r=(round(float(r), 3) if np.isfinite(r) else None),
                            blend_dflux=(round(float(ratio), 3) if np.isfinite(ratio) else None))
            for i in by_sid[sid]:
                rows[i].update(vals)

    if verbose:
        n_s = len({int(r['star_id']) for r in rows if r.get('blend_role') == 'S'})
        print(f'  混源标注: {len(rows)} 条候选 / {m} 颗星 / 伴星 {n_s} / 簇 {len(groups)}')
    return rows


def summarize(rows):
    sats = {int(r['star_id']) for r in rows if r.get('blend_role') == 'S'}
    clusters = {}
    for r in rows:
        if (r.get('blend_n') or 1) > 1:
            clusters.setdefault(int(r.get('blend_of') or -1), set()).add(int(r['star_id']))
    return dict(n=len(rows), n_star=len({int(r['star_id']) for r in rows}),
                n_sat=len(sats), n_cluster=len(clusters),
                worst=max((len(v) for v in clusters.values()), default=0))
