# -*- coding: utf-8 -*-
"""L1 缓存：h5 → npz，落在 E 盘 NVMe。

为什么必须有这一层（实测）：
  · D 盘是 Teclast USB3.1 外置 SSD，顺序读 40 MB/s
  · 一个 stamp 有 2 万个独立 dataset，随机读，装配一块 79.8 s
  · 换参数重算时若回读 h5，每块再花 80 s —— 多版本并存直接变得不可行
  · npz 在 E 盘 NVMe（1,782 MB/s），读一块 2–3 s

★ 关键：h5 的 lightcurve 里**没有 snr**，也**没有质量 flag**。
  snr = flux / ferr（现算）；
  flag 按官方 HDF5DataSet.read_lc 口径自建：
    bad_subt = (sigma_subt>3) | (npix_subt<=0)          → 1
    bad_phot = (sigma_phot>3) | (ferr<=0) | 非有限 |
               (npix_phot<25) | (ferr>2e4) | 未命中image → 2
  两者都坏 → 3。这些必须在 ingest 时算好存下，否则每次重算要回读 h5。

存储结构（长表，不是 2 万个 dataset）：
  meta : star_id, ra, dec, x, y, flux_base, ferr_base, clipped, n_raw
  obs  : star_idx, image_idx, flux_diff, ferr, flag, img_flag
  mjd  : float64 (n_frame，按时间升序)
  attrs: mag_zero, f_limit

★ 纪律 C3：obs 存**全量点**，绝不在这里按 emag/snr 过滤。
  过滤只发生在 LS 之前（contracts.ls_mask）。
"""
from __future__ import annotations

import time
from pathlib import Path

import h5py
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from . import contracts as K
from . import h5fields

# 装配一块就要 WCS(H) 重算一次日期关键字，警告内容永远一样、且与科学无关。
# 在模块导入时注册一次，整条 chain 都干净（见 contracts.silence_fits_datfix）。
K.silence_fits_datfix()

OBS_DTYPE = np.dtype([
    ('star_idx', np.int32),
    ('image_idx', np.int32),
    ('flux_diff', np.float32),      # float32 够：差分通量量级 1e2–1e4，精度远高于 1e-4
    ('ferr', np.float32),
    ('flag', np.int8),              # 0..3，自建口径
    ('img_flag', np.int16),
])

META_DTYPE = np.dtype([
    ('star_id', np.int64),
    ('ra', np.float64),
    ('dec', np.float64),
    ('x', np.float64),
    ('y', np.float64),
    ('flux_base', np.float64),      # 已按 f_limit 钳制
    ('ferr_base', np.float64),
    ('clipped', np.int8),           # 基线通量低于探测极限（暗源，必标）
    ('n_raw', np.int32),
])


def _frame_index(iid_sorted, d_ids):
    """image_id → 「按 mjd 排序后的帧位置」，未命中 -1。

    这是旧实现 `col_of = {int(v): int(i) for i, v in enumerate(iid[order])}`
    的向量等价物。旧写法对每颗星的每一帧做一次 dict 查找：
    20,010 星 × ~926 帧 = **1,850 万次 Python 迭代**，实测占装配时间约 2 s。
    searchsorted 版本实测基线 11.94 s → 8.61 s（含 read_direct）。
    """
    nf = len(iid_sorted)
    if nf == 0:
        return np.full(len(d_ids), -1, np.int32)
    pos = np.searchsorted(iid_sorted, d_ids, side='left')
    pc = np.clip(pos, 0, nf - 1)
    hit = (pos < nf) & (iid_sorted[pc] == d_ids)
    return np.where(hit, pc, -1).astype(np.int32)


def _assemble(src):
    """h5 → (meta, obs, mjd_sorted, (mag_zero, f_limit, n_frame))。纯内存，不落盘。

    单块只算一次时 npz 没有价值 —— 它的 48× 加速只在"换参数重算"时才用得上。
    """
    with h5py.File(src, 'r') as f:
        mz = float(f['metadata'].attrs[K.MAG_ZERO_KEY])
        H = fits.Header.fromstring(f['reference/header'][()])   # ★ 必须 [()]
        f_lim = K.flux_limit(H)
        W = WCS(H)

        # 字段名统一由 h5fields 解析（别名表见 dreams/h5fields.py）。
        # 原本这里是硬编码 'flux_base' / 'image_id' ……，一个 stamp 改名就整块崩。
        env = h5fields.resolve(f, label=str(src))
        k_img_iid = h5fields.require_block(env, 'image', 'image_id')
        k_img_mjd = h5fields.require_block(env, 'image', 'mjd')
        k_img_flag = env['image'].get('flag')
        k_sig_sub = env['image'].get('sigma_subt')
        k_npix_sub = env['image'].get('npix_subt')
        k_b_sid = h5fields.require_block(env, 'baseline', 'star_id')
        k_fb = h5fields.require_block(env, 'baseline', 'flux_base')
        k_fe = h5fields.require_block(env, 'baseline', 'ferr_base')
        k_bx = env['baseline'].get('x')
        k_by = env['baseline'].get('y')
        k_lc_iid = h5fields.require_block(env, 'lightcurve', 'image_id')
        k_lc_flux = h5fields.require_block(env, 'lightcurve', 'flux')
        k_lc_ferr = h5fields.require_block(env, 'lightcurve', 'ferr')
        k_sig_phot = env['lightcurve'].get('sigma_phot')
        k_npix_phot = env['lightcurve'].get('npix_phot')

        # ---- 帧级（按 mjd 升序）----
        img = f['image/data'][:]
        iid = img[k_img_iid].astype(np.int64)
        mjd = img[k_img_mjd].astype(np.float64)
        flag_img = (img[k_img_flag].astype(np.int16) if k_img_flag
                    else np.zeros(len(img), np.int16))
        sig_sub = (img[k_sig_sub].astype(np.float32) if k_sig_sub
                   else np.zeros(len(img), np.float32))
        npix_sub = (img[k_npix_sub].astype(np.int32) if k_npix_sub
                    else np.ones(len(img), np.int32))
        bad_sub = (sig_sub > 3.0) | (npix_sub <= 0)
        order = np.argsort(mjd)

        #   原实现里 `bad_sub` 保持**原始顺序**，却拿 idx（排序后位置）去索引它
        #   （`bs = bad_sub[idx]`），而 `flag_img` 走的是 `flag_img[order][idx]` ——
        #   两者索引基准不同。实测 6 个 stamp 的 image 表本来就按 mjd 升序、
        #   argsort 恒等，所以这个错位从未暴露；一旦某块无序，flag 与 img_flag
        #   会按不同帧组合，且**不会报错**。这里统一排序，行为不变但不再脆弱。
        flag_img_s = flag_img[order]
        bad_sub_s = bad_sub[order]
        iid_sorted = iid[order]
        n_frame = len(iid)

        # ---- baseline（按 star_id 索引 + 钳制）----
        base = f['baseline/data'][:]
        b_sid = base[k_b_sid].astype(np.int64)
        bo = np.argsort(b_sid)
        b_sid_s = b_sid[bo]
        fb_raw = base[k_fb][bo].astype(np.float64)
        fe_raw = base[k_fe][bo].astype(np.float64)
        fb_cl, fe_cl = K.clamp_base_flux(fb_raw, fe_raw, f_lim)
        clipped = (fb_raw < f_lim).astype(np.int8)
        # x/y 只用于 WCS 反算坐标；缺了给 nan（meta.ra/dec 会跟着是 nan），不中断装配。
        bx = base[k_bx][bo].astype(np.float64) if k_bx else np.full(len(base), np.nan)
        by = base[k_by][bo].astype(np.float64) if k_by else np.full(len(base), np.nan)

        names = sorted(f['lightcurve'].keys(), key=lambda s: int(s.split('_')[-1]))
        n_star = len(names)
        meta = np.zeros(n_star, dtype=META_DTYPE)
        meta['flux_base'] = np.nan
        meta['ferr_base'] = np.nan

        chunks = []
        lbuf = None                 # 复用的光变读取缓冲：read_direct 直接读进来，不新建数组
        for i, key in enumerate(names):
            sid = int(key.split('_')[-1])
            meta['star_id'][i] = sid
            ds = f['lightcurve/' + key]
            n = int(ds.shape[0])        # 行数不读数据就能拿，空组直接跳过
            meta['n_raw'][i] = n

            j = np.searchsorted(b_sid_s, sid)
            if j < len(b_sid_s) and b_sid_s[j] == sid:
                meta['flux_base'][i] = fb_cl[j]
                meta['ferr_base'][i] = fe_cl[j]
                meta['clipped'][i] = clipped[j]
                meta['x'][i] = bx[j]
                meta['y'][i] = by[j]
                fb = fb_cl[j]
            else:
                fb = np.nan
            if n == 0:
                continue

            # read_direct 到预分配缓冲：省掉 h5py 每次新建数组 + compound 类型协商。
            # 实测这一项单独就把「读 20,010 组」从 9.12 s 压到 6.78 s。
            if lbuf is None or lbuf.shape[0] < n:
                lbuf = np.empty(max(n, 1024), dtype=ds.dtype)
            d = lbuf[:n]
            ds.read_direct(d)

            idx = _frame_index(iid_sorted, d[k_lc_iid].astype(np.int64))
            keep = idx >= 0
            if not keep.all():
                idx = idx[keep]
                dd = d[keep]
            else:
                dd = d

            flux_diff = dd[k_lc_flux].astype(np.float64)
            ferr = dd[k_lc_ferr].astype(np.float64)
            sig_phot = (dd[k_sig_phot].astype(np.float64)
                        if k_sig_phot else np.zeros(len(dd)))
            npix_phot = (dd[k_npix_phot].astype(np.float64)
                         if k_npix_phot else np.full(len(dd), 999.0))

            with np.errstate(invalid='ignore', divide='ignore'):
                flux = fb - flux_diff
                snr = flux / ferr

            # 官方口径的质量旗标（probe_group.py:146-155）
            bad_phot = ((sig_phot > 3.0) | ~(ferr > 0)
                        | ~np.isfinite(flux_diff) | ~np.isfinite(ferr)
                        | (npix_phot < 25) | (ferr > 2e4)
                        | ~np.isfinite(flux))
            bs = bad_sub_s[idx]
            bp = bad_phot
            flag = np.zeros(len(dd), dtype=np.int8)
            flag[bs] = 1
            flag[bp] = 2
            flag[bs & bp] = 3

            m = len(idx)
            # np.empty 而非 np.zeros：OBS_DTYPE 的 6 个字段下面全部赋值，
            # 省掉 18,529,260 行 × 19 B = 352 MB 的零填充。
            o = np.empty(m, dtype=OBS_DTYPE)
            o['star_idx'] = i
            o['image_idx'] = idx
            o['flux_diff'] = np.nan_to_num(flux_diff, nan=0.0).astype(np.float32)
            o['ferr'] = np.nan_to_num(ferr, nan=0.0).astype(np.float32)
            o['flag'] = flag
            o['img_flag'] = flag_img_s[idx]
            chunks.append(o)

        # WCS 反算真坐标（catalog.ra 是 -1 占位符，C2）
        gxy = np.isfinite(meta['x']) & np.isfinite(meta['y'])
        meta['ra'] = np.nan
        meta['dec'] = np.nan
        if gxy.any():
            ra, dec = W.all_pix2world(meta['x'][gxy], meta['y'][gxy], 0)
            meta['ra'][gxy] = ra
            meta['dec'][gxy] = dec

    obs = (np.concatenate(chunks) if chunks
           else np.zeros(0, dtype=OBS_DTYPE))
    return meta, obs, mjd[order], (mz, f_lim, float(n_frame))


def ingest(stamp, band='z', force=False, verbose=True):
    """h5 → npz。返回 dict(stamp, band, path, n_star, n_obs, secs)。"""
    dst = K.npz_path(stamp, band)
    src = K.LC_DIR / f'lc_{stamp}_{band}.h5'
    if not src.exists():
        raise FileNotFoundError(f'缺 h5: {src}')
    if dst.exists() and not force:
        try:
            z = np.load(dst, allow_pickle=False)
            info = dict(stamp=stamp, band=band, path=str(dst),
                        n_star=int(z['meta'].shape[0]),
                        n_obs=int(z['obs'].shape[0]), secs=0.0, cached=True)
            z.close()
            return info
        except Exception:
            pass                      # 缓存坏了就重建

    t0 = time.time()
    meta, obs, mjd_s, attrs = _assemble(src)
    mz, f_lim, n_frame = attrs

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + '.tmp.npz')
    np.savez_compressed(tmp, meta=meta, obs=obs, mjd=mjd_s,
                        attrs=np.array([mz, f_lim, n_frame], dtype=np.float64))
    tmp.replace(dst)
    secs = time.time() - t0
    if verbose:
        mb = dst.stat().st_size / 1e6
        print(f'  ingest {stamp}_{band}: {len(meta):,} 星 / {len(obs):,} 点 → '
              f'{mb:.1f} MB  用时 {secs:.1f}s')
    return dict(stamp=stamp, band=band, path=str(dst), n_star=len(meta),
                n_obs=len(obs), secs=secs, cached=False)


class Block:
    """加载后的 npz 缓存（常驻内存，一次处理多频段复用）。"""

    def __init__(self, stamp, band='z', auto_ingest=True):
        p = K.npz_path(stamp, band)
        if not p.exists():
            if not auto_ingest:
                raise FileNotFoundError(f'缺缓存: {p}')
            ingest(stamp, band, verbose=False)
        z = np.load(p, allow_pickle=False)
        self.stamp = stamp
        self.band = band
        self.meta = z['meta']
        self.obs = z['obs']
        self.mjd = z['mjd']
        mz, f_lim, n_frame = z['attrs']
        self.mag_zero = float(mz)
        self.f_limit = float(f_lim)
        self.n_frame = int(n_frame)
        z.close()
        self._bounds = np.searchsorted(self.obs['star_idx'],
                                       np.arange(len(self.meta) + 1))
        self._tsec = None
        self._gid = None

    @classmethod
    def from_h5(cls, src, stamp=None, band='z'):
        """直接从 h5 装配，不落 npz —— 流式模式专用（下到 E 盘、算完即删）。

        """
        src = Path(src)
        meta, obs, mjd_s, attrs = _assemble(src)
        self = cls.__new__(cls)
        nm = src.name
        tail = f'_{band}.h5'
        if stamp is None:
            stamp = nm[3:-len(tail)] if (nm.startswith('lc_') and nm.endswith(tail)) else nm
        self.stamp = stamp
        self.band = band
        self.meta = meta
        self.obs = obs
        self.mjd = mjd_s
        self.mag_zero = float(attrs[0])
        self.f_limit = float(attrs[1])
        self.n_frame = int(attrs[2])
        self._bounds = np.searchsorted(self.obs['star_idx'],
                                       np.arange(len(self.meta) + 1))
        self._tsec = None
        self._gid = None
        return self

    # ---- 基础量 ----
    @property
    def star_ids(self):
        return self.meta['star_id']

    @property
    def global_ids(self):
        """天体唯一身份（跨块跨 stamp 不变），查星表拿，块内只算一次。

        块内 star_id 只是块内序号：块边界重叠 + D01/D02 双 stamp 会让同一颗星
        散成多条候选。global_id 才是身份，cand 表拿它做判重。
        """
        if self._gid is None:
            from dreams import catgid
            try:
                g, _sep = catgid.lookup(self.ra, self.dec)
            except Exception as e:                      # 铁律 9：不许静默降级
                raise RuntimeError(
                    f'{self.stamp}: global_id 反查失败（{e}）。'
                    f'星表缺了会让跨块判重全部失效，必须修好再挖。') from e
            self._gid = g
        return self._gid

    @property
    def ra(self):
        return self.meta['ra']

    @property
    def dec(self):
        return self.meta['dec']

    def obs_of(self, i):
        return self.obs[self._bounds[i]:self._bounds[i + 1]]

    def lightcurve(self, i, mode='ls'):
        """返回 dict(t, mag, emag, flux, snr, flag) 。

        mode='ls'  → 严格口径（flag==0, img_flag==0, snr>=5, emag<0.5）
        mode='fig' → 宽松口径（flag<=1, flux>0），出图用
        mode='all' → 全量点，只在诊断时用
        """
        o = self.obs_of(i)
        if len(o) == 0:
            return None
        fb = self.meta['flux_base'][i]
        if not np.isfinite(fb):
            return None
        t = self._t()[o['image_idx']]
        flux = fb - o['flux_diff'].astype(np.float64)
        with np.errstate(invalid='ignore', divide='ignore'):
            mag = K.mag_from_diff(self.mag_zero, fb, o['flux_diff'].astype(np.float64))[0]
            emag = K.emag_from_ferr(flux, o['ferr'].astype(np.float64))
            snr = flux / o['ferr'].astype(np.float64)

        if mode == 'all':
            return dict(t=t, mag=mag, emag=emag, flux=flux, snr=snr,
                        flag=o['flag'], img_flag=o['img_flag'])
        if mode == 'ls':
            ok = K.ls_mask(o['flag'], o['img_flag'], snr, mag, emag, emag)
            ok &= np.isfinite(flux) & (flux > 0)
        elif mode == 'fig':
            ok = K.fig_mask(o['flag'], mag, emag, flux)
        else:
            raise ValueError(f'未知 mode {mode}')
        return dict(t=t[ok], mag=mag[ok], emag=emag[ok], flux=flux[ok],
                    snr=snr[ok], flag=o['flag'][ok], img_flag=o['img_flag'][ok])

    def _t(self, light_travel=True):
        """时间轴（秒），含光行时改正。全块共享，只算一次。"""
        if self._tsec is not None:
            return self._tsec
        import astropy.units as u
        from astropy.time import Time
        from astropy.coordinates import SkyCoord, EarthLocation
        ctio = EarthLocation.from_geodetic(-70.806 * u.deg, -30.169 * u.deg, 2200 * u.m)
        ra_c = float(np.nanmedian(self.ra)) if np.isfinite(self.ra).any() else 268.2
        dec_c = float(np.nanmedian(self.dec)) if np.isfinite(self.dec).any() else -30.0
        tt = Time(self.mjd, format='mjd', scale='utc')
        if light_travel:
            lt = tt.light_travel_time(SkyCoord(ra_c * u.deg, dec_c * u.deg),
                                      kind='heliocentric', location=ctio)
            tb = tt.tdb.mjd + lt.jd
        else:
            tb = tt.tdb.mjd
        self._tsec = (tb - tb[0]) * 86400.0
        return self._tsec

    def stats(self):
        return dict(stamp=self.stamp, band=self.band, n_star=len(self.meta),
                    n_obs=len(self.obs), n_frame=self.n_frame,
                    mag_zero=self.mag_zero, f_limit=self.f_limit,
                    baseline_d=float(self.mjd[-1] - self.mjd[0]) if self.n_frame else 0.0,
                    n_clipped=int(self.meta['clipped'].sum()))

    # ══════════════════════════════════════════════════════════════
    def build_matrix(self, mode='ls', min_pts=None):
        """一次扫描铺成 (n_star, n_frame) 矩阵，供 LS 矩阵乘使用。

        返回 dict:
          Yc  (Ns,Nt) f32  已去均值、按权重掩零
          Wn  (Ns,Nt) f32  归一化权重
          Wf  (Ns,Nt) f32  原始权重（精修时要用）
          Yf  (Ns,Nt) f32  原始 mag（振幅计算要用）
          ngood (Ns,) int32  有效点数
          magmed (Ns,) f32
          ras, decs (Ns,) f64

        ★ 只扫一遍。早先的实现在 gpu_period.py 里扫了两遍，白费一倍时间。
        """
        min_pts = min_pts if min_pts is not None else K.MIN_PTS
        Ns = len(self.meta)
        Nt = self.n_frame
        Yf = np.zeros((Ns, Nt), dtype=np.float32)
        Wf = np.zeros((Ns, Nt), dtype=np.float32)
        Yc = np.zeros((Ns, Nt), dtype=np.float32)
        Wn = np.zeros((Ns, Nt), dtype=np.float32)
        ngood = np.zeros(Ns, dtype=np.int32)
        magmed = np.full(Ns, np.nan, dtype=np.float32)
        mzb = self.meta['flux_base']
        mz = self.mag_zero

        for i in range(Ns):
            o = self.obs_of(i)
            if len(o) == 0:
                continue
            fb = mzb[i]
            if not np.isfinite(fb):
                continue
            idx = o['image_idx']
            flux = fb - o['flux_diff'].astype(np.float64)
            with np.errstate(invalid='ignore', divide='ignore'):
                mag = mz - 2.5 * np.log10(flux)
                emag = np.abs(2.5 / np.log(10) * o['ferr'].astype(np.float64) / flux)
                snr = flux / o['ferr'].astype(np.float64)
            if mode == 'ls':
                ok = K.ls_mask(o['flag'], o['img_flag'], snr, mag, emag, emag)
                ok &= np.isfinite(flux) & (flux > 0)
            else:
                ok = K.fig_mask(o['flag'], mag, emag, flux)
            m = int(ok.sum())
            ngood[i] = m
            if m == 0:
                continue
            magmed[i] = float(np.median(mag[ok]))
            if m < min_pts:
                continue
            j = idx[ok]
            # 同一帧重复只留第一个
            _, uniq = np.unique(j, return_index=True)
            j = j[uniq]
            Yf[i, j] = mag[ok][uniq]
            Wf[i, j] = (1.0 / emag[ok][uniq] ** 2).astype(np.float32)
            ngood[i] = len(j)

        sumw = Wf.sum(axis=1, keepdims=True)
        mean = (Wf * Yf).sum(axis=1, keepdims=True) / np.maximum(sumw, 1e-30)
        Yc = (Yf - mean) * (Wf > 0)
        wmax = np.maximum(Wf.max(axis=1, keepdims=True), 1e-30)
        Wn = Wf / wmax
        return dict(Yc=Yc.astype(np.float32), Wn=Wn.astype(np.float32),
                    Wf=Wf, Yf=Yf, ngood=ngood, magmed=magmed,
                    ras=self.ra.astype(np.float64), decs=self.dec.astype(np.float64))


def ensure(stamp, band='z', force=False):
    return ingest(stamp, band, force=force, verbose=True)


def cache_stats():
    ps = sorted(K.CACHE_DIR.glob('*.npz'))
    tot = sum(p.stat().st_size for p in ps)
    return dict(n=len(ps), bytes=tot)
