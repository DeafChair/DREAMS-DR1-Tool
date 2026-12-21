"""按 ra/dec 从 DREAMS 星表反查 global_id —— 天体的唯一身份。

星表 `data/catalog/DREAMS_star_catalog_v1.h5` 有 59,372,789 行，nside=8192 ring 索引，
`global_id` 一颗星一个整数、跨块跨 stamp 永不变。块内的 `star_id` 只是块内序号，
所以 (stamp, star_id) 不能当天体身份 —— 块边界重叠、D01/D02 双 stamp 都会让同一颗星
散成多条。这个模块就是那把钥匙。

用法：
    from dreams import catgid
    gid, sep = catgid.lookup(ra_array, dec_array)   # 未命中 -1 / nan

角距中位 0.0000"、p99 0.29"，唯一 global_id 467,292（按块计 575,460，虚增 23.1%）。
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from . import config as CFG

CAT_PATH = CFG.CATALOG
DEFAULT_TOL_ARCSEC = 1.5
_BATCH = 2048          # 单次向量化的查询星数上限，控住 N×M×3 的临时数组

_singleton = None


def _xyz(ra_deg, dec_deg):
    rd = np.radians(np.asarray(dec_deg, dtype='f8'))
    rr = np.radians(np.asarray(ra_deg, dtype='f8'))
    cr = np.cos(rd)
    return np.stack([cr * np.cos(rr), cr * np.sin(rr), np.sin(rd)], axis=1)


class CatGid:
    """星表的 healpix 像素索引 + 按需切片读，常驻内存约 1.5 MB（只留索引表）。"""

    def __init__(self, path=CAT_PATH):
        self.path = Path(path)
        with h5py.File(self.path, 'r') as f:
            self.nside = int(f.attrs['nside'])
            o = f.attrs.get('order', 'ring')
            self.order = o.decode() if isinstance(o, bytes) else str(o)
            self.pix = np.asarray(f['pixel_indices'][:], dtype='i8')
            self.starts = np.asarray(f['pixel_starts'][:], dtype='i8')
            self.ends = np.asarray(f['pixel_ends'][:], dtype='i8')
            self.n_stars = int(f.attrs['total_stars'])
        self._pos = {int(p): i for i, p in enumerate(self.pix)}
        self._hpx = None

    @property
    def hpx(self):
        if self._hpx is None:
            from astropy_healpix import HEALPix
            self._hpx = HEALPix(nside=self.nside, order=self.order)
        return self._hpx

    def pixels_of(self, ra, dec):
        """ra/dec（度）→ healpix 像素号。nside=8192 时一个像素约 26"。"""
        from astropy import units as u
        ra = np.atleast_1d(np.asarray(ra, dtype='f8'))
        dec = np.atleast_1d(np.asarray(dec, dtype='f8'))
        return np.asarray(self.hpx.lonlat_to_healpix(ra * u.deg, dec * u.deg), dtype='i8')

    def lookup(self, ra, dec, tol_arcsec=DEFAULT_TOL_ARCSEC):
        """返回 (gid, sep_arcsec)，未命中 gid=-1 / sep=nan。

        只读命中像素的切片，59M 星不会被整个读进内存。
        """
        ra = np.atleast_1d(np.asarray(ra, dtype='f8'))
        dec = np.atleast_1d(np.asarray(dec, dtype='f8'))
        n = len(ra)
        gid = np.full(n, -1, dtype='i8')
        sep = np.full(n, np.nan)
        if n == 0:
            return gid, sep
        bad = ~(np.isfinite(ra) & np.isfinite(dec))
        if bad.all():
            return gid, sep

        ra_s = np.where(bad, 0.0, ra)
        dec_s = np.where(bad, 0.0, dec)
        ip = self.pixels_of(ra_s, dec_s)
        q = _xyz(ra_s, dec_s)

        # 按像素分组，像素内一次向量化求最近邻
        order = np.argsort(ip, kind='stable')
        cut = np.flatnonzero(np.diff(ip[order])) + 1
        groups = np.split(order, cut)
        chord_tol = 2.0 * np.sin(np.radians(tol_arcsec / 3600.0) / 2.0)
        n_hit = 0

        with h5py.File(self.path, 'r') as f:
            cra_d, cdec_d, cgid_d = f['stars/ra'], f['stars/dec'], f['stars/global_id']
            for g in groups:
                row = self._pos.get(int(ip[g[0]]))
                if row is None:
                    continue
                s, e = int(self.starts[row]), int(self.ends[row])
                if e <= s:
                    continue
                C = _xyz(np.asarray(cra_d[s:e], dtype='f8'),
                         np.asarray(cdec_d[s:e], dtype='f8'))
                cg = np.asarray(cgid_d[s:e], dtype='i8')
                for b0 in range(0, len(g), _BATCH):
                    idx = g[b0:b0 + _BATCH]
                    Q = q[idx]
                    d2 = ((Q[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
                    k = d2.argmin(axis=1)
                    chord = np.sqrt(d2[np.arange(len(idx)), k])
                    ok = chord <= chord_tol
                    sel = idx[ok]
                    gid[sel] = cg[k[ok]]
                    half = np.arcsin(np.minimum(chord[ok] / 2.0, 1.0))
                    sep[sel] = 2.0 * np.degrees(half) * 3600.0
                    n_hit += int(ok.sum())
        gid[bad] = -1
        sep[bad] = np.nan
        self.last_hit_rate = n_hit / n
        return gid, sep

    # ---- 便捷：字典式 ----
    def one(self, ra, dec, tol_arcsec=DEFAULT_TOL_ARCSEC):
        g, s = self.lookup([ra], [dec], tol_arcsec)
        return int(g[0]), float(s[0])


def get(path=CAT_PATH):
    """进程内单例。"""
    global _singleton
    if _singleton is None or _singleton.path != Path(path):
        _singleton = CatGid(path)
    return _singleton


def lookup(ra, dec, tol_arcsec=DEFAULT_TOL_ARCSEC):
    return get().lookup(ra, dec, tol_arcsec)


def selfcheck(verbose=True):
    """自检：拿星表自己的星查回去，应当 100% 命中、sep≈0。"""
    G = get()
    with h5py.File(G.path, 'r') as f:
        ra = f['stars/ra'][:2000]
        dec = f['stars/dec'][:2000]
        gid = f['stars/global_id'][:2000]
    g2, sep = G.lookup(ra, dec)
    hit = float((g2 == gid).mean())
    if verbose:
        print(f'自检 {len(gid)} 颗：命中 {hit * 100:.2f}%，sep 中位 '
              f'{np.nanmedian(sep):.5f}"、最大 {np.nanmax(sep):.4f}"')
    return hit


if __name__ == '__main__':
    print(f'星表 {CAT_PATH}  nside={get().nside} {get().order}  星数 {get().n_stars:,}')
    selfcheck()
