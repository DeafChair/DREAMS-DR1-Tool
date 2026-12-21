# -*- coding: utf-8 -*-
"""按坐标在块里定位星：以 lightcurve 组为起点，WCS 反算坐标，超半径拒绝。

为什么单独成模块
----------------
同一条逻辑此前散在 `tmp/q_coord_and_find.py`、`tmp/q_target_e.py`、`tmp/q_galcenter_abcd.py`
等五套一次性脚本里，各写一套，且**没有一处会在角距超限时拒绝出图** ——
于是出现过"按坐标找 A，图画的是 8″ 外的 B"。


1. **WCS 不是"优先"，是唯一可靠源**。
   但 DREAMS 的 `catalog.ra/dec` 是 **-1 占位符**（契约 C2，见 npzcache 的注释），
   所以兜底必须硬校验 `0 <= ra < 360`；实际能用的只有 WCS 反算。
   `source` 字段把这件事显式化，谁用了兜底一眼看得见。

2. **不只返回最近那一颗**。
   默认 5″ 内可能有多颗星。铁律 1 的混源事故（3″ 内所有 oid 全并成一条光变 = 造出假振幅假周期）
   就是从"只看最近一颗"开始的。所以返回值里带 `candidates`，把半径内所有星都交出来，
   由调用方决定是否接受。

3. **超半径 raise，异常里带最近的星**。
   「为避免绘制错误目标，停止测试」—— 确认不了是哪颗星，就不出图。
   但异常对象携带 `nearest`，让人能在报错里直接看到"其实最近的是谁、差多少"。

用法
----
    from dreams import locate
    with h5py.File(src, 'r') as f:
        hit = locate.find_nearest(f, 267.388650, -29.598037, radius_arcsec=5.0)
        hit['star_id']          # 最近那颗
        hit['candidates']       # 半径内全部（按角距升序）

    # 只要坐标表
    c = locate.block_coords(f)
    c['star_id'], c['ra'], c['dec'], c['source']
"""
from __future__ import annotations

import numpy as np

from . import h5fields

__all__ = [
    'TargetNotFound', 'AmbiguousTarget',
    'angular_separation_arcsec', 'block_coords', 'select_nearest', 'find_nearest',
    'DEFAULT_RADIUS_ARCSEC',
]

DEFAULT_RADIUS_ARCSEC = 5.0
_ARCSEC_PER_RAD = 206264.80624709636


class TargetNotFound(LookupError):
    """半径内没有可定位的星。

    属性：
        nearest : dict | None  块内最近的星（哪怕超出半径），便于判断是坐标写错还是块选错
        radius_arcsec : float
    """

    def __init__(self, msg, nearest=None, radius_arcsec=None):
        super().__init__(msg)
        self.nearest = nearest
        self.radius_arcsec = radius_arcsec


class AmbiguousTarget(LookupError):
    """半径内有多颗星，且调用方要求唯一命中（`strict=True`）。

    属性：
        candidates : list[dict]  按角距升序
    """

    def __init__(self, msg, candidates=None):
        super().__init__(msg)
        self.candidates = candidates or []


def angular_separation_arcsec(ra1, dec1, ra2, dec2):
    """球面角距离（角秒），haversine，向量化。

    RA 跨 0° 天然正确（sin 是周期函数），不需要 `(ra2-ra1+180)%360-180` 那种手工归约。
    支持标量 / 数组任意组合，广播交给 numpy。
    """
    # ★ 必须逐项转换：np.deg2rad([标量, 数组, ...]) 对异构形状会抛
    #   "inhomogeneous shape"，而 find_nearest 正好是「标量, 标量, 数组, 数组」的调用式。
    ra1 = np.deg2rad(np.asarray(ra1, dtype=np.float64))
    dec1 = np.deg2rad(np.asarray(dec1, dtype=np.float64))
    ra2 = np.deg2rad(np.asarray(ra2, dtype=np.float64))
    dec2 = np.deg2rad(np.asarray(dec2, dtype=np.float64))
    hav = (np.sin((dec2 - dec1) / 2.0) ** 2
           + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2.0) ** 2)
    return 2.0 * np.arcsin(np.sqrt(np.clip(hav, 0.0, 1.0))) * _ARCSEC_PER_RAD


def _wcs_of(h5file):
    """块里的 celestial WCS；没有就 None（不抛，由调用方降级到 catalog）。"""
    from astropy.io import fits
    from astropy.wcs import WCS
    if 'reference/header' not in h5file:
        return None
    try:
        H = fits.Header.fromstring(h5file['reference/header'][()])
        W = WCS(H)
        return W if W.has_celestial else None
    except Exception:
        return None


def block_coords(h5file, env=None, with_catalog_fallback=True):
    """反算整块每颗星的 RA/Dec。

    起点是 **baseline 的 star_id**（真正有基准测光的星），不是 catalog 行 ——
    catalog 可能有星而 baseline 没有，那种星取不到 flux_base，不该出现在候选里。

    返回 dict：
        star_id : (N,) int64
        ra, dec : (N,) float64，取不到的为 nan
        source  : (N,) '<U7'，逐颗标注 'wcs' / 'catalog' / 'none'
        n_wcs, n_catalog : int  两种来源各多少颗
        wcs_ok  : bool  该块是否有可用 WCS
    """
    env = env or h5fields.resolve(h5file)
    base = h5file['baseline/data'][:]
    sid = base[h5fields.require_block(env, 'baseline', 'star_id')].astype(np.int64)
    n = len(sid)
    kx, ky = env['baseline'].get('x'), env['baseline'].get('y')

    ra = np.full(n, np.nan)
    dec = np.full(n, np.nan)
    source = np.full(n, 'none', dtype='<U7')

    # ── 第一源：baseline x/y + WCS（C2：catalog.ra 是 -1 占位符，只有这条可信）──
    W = _wcs_of(h5file)
    if W is not None and kx and ky:
        x = base[kx].astype(np.float64)
        y = base[ky].astype(np.float64)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.any():
            try:
                w_ra, w_dec = W.all_pix2world(x[ok], y[ok], 0)
                valid = (np.isfinite(w_ra) & np.isfinite(w_dec)
                         & (w_ra >= 0) & (w_ra < 360) & (w_dec >= -90) & (w_dec <= 90))
                idx = np.flatnonzero(ok)[valid]
                ra[idx] = np.asarray(w_ra)[valid]
                dec[idx] = np.asarray(w_dec)[valid]
                source[idx] = 'wcs'
            except Exception:
                pass

    # ── 兜底：catalog RA/Dec，仅补 WCS 没定出来的，且必须过有效区间 ──
    if with_catalog_fallback and 'catalog/data' in h5file:
        cenv = env.get('catalog')
        if cenv:
            cat = h5file['catalog/data'][:]
            k_cs = cenv.get('star_id')
            k_cra, k_cdec = cenv.get('ra'), cenv.get('dec')
            if k_cs and k_cra and k_cdec:
                csid = cat[k_cs].astype(np.int64)
                cra = cat[k_cra].astype(np.float64)
                cdec = cat[k_cdec].astype(np.float64)
                # -1 占位符与 nan 都被这个条件挡掉
                cvalid = (np.isfinite(cra) & np.isfinite(cdec)
                          & (cra >= 0) & (cra < 360) & (cdec >= -90) & (cdec <= 90))
                if cvalid.any():
                    need = np.isnan(ra)
                    if need.any():
                        # catalog 可能比 baseline 多/少行：用字典对齐，不假设同序
                        lookup = {int(s): (float(a), float(b))
                                  for s, a, b, v in zip(csid, cra, cdec, cvalid) if v}
                        hit_idx, hit_val = [], []
                        for i in np.flatnonzero(need):
                            v = lookup.get(int(sid[i]))
                            if v is not None:
                                hit_idx.append(i)
                                hit_val.append(v)
                        if hit_idx:
                            hit_idx = np.asarray(hit_idx)
                            vals = np.asarray(hit_val)
                            ra[hit_idx] = vals[:, 0]
                            dec[hit_idx] = vals[:, 1]
                            source[hit_idx] = 'catalog'

    return dict(star_id=sid, ra=ra, dec=dec, source=source,
                n_wcs=int(np.count_nonzero(source == 'wcs')),
                n_catalog=int(np.count_nonzero(source == 'catalog')),
                wcs_ok=W is not None)


def select_nearest(coords, ra, dec, radius_arcsec=DEFAULT_RADIUS_ARCSEC,
                   strict=False, max_candidates=10):
    """纯选择逻辑：给一张坐标表，返回命中 / 抛异常。不读 h5，可单测。

    `coords` 就是 block_coords() 的返回值（至少要有 star_id / ra / dec / source）。
    """
    ra_arr, dec_arr = coords['ra'], coords['dec']
    usable = np.isfinite(ra_arr) & np.isfinite(dec_arr)

    if not usable.any():
        raise TargetNotFound(
            '这个块里没有任何一颗星取到了 RA/Dec：'
            f'baseline 有 {len(ra_arr)} 颗，catalog 兜底补到 {coords.get("n_catalog", 0)} 颗。'
            '检查 reference/header 是否含 WCS，以及 catalog.ra 是否为 -1 占位符。',
            radius_arcsec=radius_arcsec)

    sep = np.full(len(ra_arr), np.inf)
    sep[usable] = angular_separation_arcsec(ra, dec, ra_arr[usable], dec_arr[usable])

    order = np.argsort(sep, kind='stable')
    within = [int(i) for i in order if sep[i] <= float(radius_arcsec)]

    def _pack(i):
        return dict(star_id=int(coords['star_id'][i]),
                    ra=float(ra_arr[i]), dec=float(dec_arr[i]),
                    sep_arcsec=float(sep[i]), source=str(coords['source'][i]))

    if not within:
        i0 = int(order[0])
        raise TargetNotFound(
            f'半径 {radius_arcsec:.2f}″ 内没有星。块内最近的一颗在 '
            f'{sep[i0]:.2f}″（star_id={int(coords["star_id"][i0])}）。'
            '为避免绘制错误目标，停止。',
            nearest=_pack(i0), radius_arcsec=radius_arcsec)

    cands = [_pack(i) for i in within[:max_candidates]]
    if strict and len(within) > 1:
        raise AmbiguousTarget(
            f'半径 {radius_arcsec:.2f}″ 内有 {len(within)} 颗星，不唯一。'
            '混源会造出假振幅假周期（铁律 1），请缩小半径或显式指定 star_id。',
            candidates=cands)

    best = cands[0]
    best.update(n_within=len(within), candidates=cands)
    return best


def find_nearest(h5file, ra, dec, radius_arcsec=DEFAULT_RADIUS_ARCSEC,
                 env=None, strict=False, max_candidates=10):
    """在块里找坐标 (ra, dec) 最近的星。

    参数
    ----
    radius_arcsec : 可接受的最大角距。超出即抛 TargetNotFound（**不返回 None**，
        不静默画错星）。
    strict : True 时，半径内有多颗星就抛 AmbiguousTarget；False（默认）返回最近的，
        但 `candidates` 里带全部，调用方应检查 `n_within`。

    返回 dict：
        star_id, ra, dec  : 命中星的
        sep_arcsec        : 与目标坐标的角距
        source            : 'wcs' / 'catalog'
        n_within          : 半径内共几颗（>1 时要留意混源，铁律 1）
        candidates        : 半径内全部，按角距升序（dict 列表，最多 max_candidates 条）

    异常
    ----
    TargetNotFound  : 半径内无星；`.nearest` 给出块内最近的星（不论多远）
    AmbiguousTarget : strict=True 且半径内多于一颗
    """
    coords = block_coords(h5file, env=env)
    return select_nearest(coords, ra, dec, radius_arcsec=radius_arcsec,
                          strict=strict, max_candidates=max_candidates)
