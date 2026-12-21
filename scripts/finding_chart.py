# -*- coding: utf-8 -*-
r"""DREAMS h5 `reference/image` finding chart（任意 stamp / star）。

数据源：h5 的 `reference/image`（参考叠加帧）与 `reference/mask`（1 = 坏像素/饱和），
目标位置取自 `baseline/data` 的 x / y。绘图走 `dreams.ps1chart.array_chart`。

用法::

    python scripts/finding_chart.py D01.N27.0304 2867
    python scripts/finding_chart.py D01.N27.0304 2867 --size 27 --label J175516.61-293654.1
    python scripts/finding_chart.py D01.N27.0304 2867 --local path/to/lc_D01.N27.0304_z.h5

默认产物写入 `DREAMS_FIG_DIR/finding_chart/<stamp>_<star>/`，`--out` 可改。
"""
from __future__ import annotations

import os

# NADC 429 立刻退回，不在核验链上空转（与 verify_target.py 同一策略）
os.environ.setdefault('DREAMS_429_FAIL_FAST', '1')

import argparse                                                       # noqa: E402
import json                                                           # noqa: E402
import sys                                                            # noqa: E402
from pathlib import Path                                              # noqa: E402

import numpy as np                                                    # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dreams import config as CFG                                     # noqa: E402
from dreams import contracts as K                                     # noqa: E402
from dreams import ps1chart as PC                                     # noqa: E402

PIX_AS = 0.263          # arcsec/px（DREAMS 论文 Fig.1 图注；ps1chart 同一口径）


def find_url(stamp, band='z'):
    man = json.loads(CFG.MANIFEST.read_text(encoding='utf-8'))
    want = f'lc_{stamp}_{band}.h5'
    for x in man['files']:
        if str(x['path']).endswith(want):
            return x['url'], int(x['size'])
    raise SystemExit(f'manifest 里没有 {want}（DREAMS_MANIFEST={CFG.MANIFEST}）')


def open_h5(stamp, local=None):
    import h5py
    if local:
        return h5py.File(local, 'r'), None
    from dreams import remoteh5 as R
    url, size = find_url(stamp)
    print(f'  远端 {url}  {size/1e6:.0f} MB（只读 reference/image，不碰光变）')
    f, fo = R.open_block(url, size)
    return f, fo


def main(argv=None):
    ap = argparse.ArgumentParser(description='DREAMS reference/image finding chart')
    ap.add_argument('stamp')
    ap.add_argument('star', type=int)
    ap.add_argument('--size', type=float, default=27.0, help='视场（角秒，默认 27）')
    ap.add_argument('--circle', type=float, default=2.2, help='红圈直径（角秒）')
    ap.add_argument('--long-px', type=int, default=1200)
    ap.add_argument('--k', type=float, default=6.0, help='asinh 拉伸的 kσ')
    ap.add_argument('--scalebar', type=float, default=10.0)
    ap.add_argument('--label', default=None, help='图上第一行标签（默认 stamp|star）')
    ap.add_argument('--out', default=None)
    ap.add_argument('--local', default=None, help='本地 h5 路径（不走 NADC）')
    ap.add_argument('--ra', type=float, default=None, help='目标 RA（算 WCS 自检用）')
    ap.add_argument('--dec', type=float, default=None)
    ap.add_argument('--mark', action='append', default=None,
                    metavar='RA,DEC,LABEL[,COLOR]',
                    help='额外标记（按 h5 reference/header 的 WCS 换算到像素，可重复）')
    a = ap.parse_args(argv)

    outdir = Path(a.out) if a.out else CFG.FIG_DIR / 'finding_chart' / f'{a.stamp}_{a.star}'
    outdir.mkdir(parents=True, exist_ok=True)
    out_png = outdir / f'ref_chart_{a.stamp}_{a.star}_{a.size:.0f}as.png'
    cache = outdir / f'ref_img_{a.stamp}_{a.star}.npz'
    # WCS 头单独存一份：标位置要靠它把 (ra,dec) 换成像素，而它只有几 KB。
    # 与 image 缓存分开存，旧 npz 不用重建。
    hdr_file = outdir / f'ref_hdr_{a.stamp}_{a.star}.npy'

    # ★ 一次远端读 4.5 MB / 35 次 range 就够：落成 npz，换视场重出图不再碰 NADC。
    if cache.exists() and not a.local:
        d = np.load(cache)
        img, mk = d['image'], d['mask'].astype(bool)
        x, y, mag = float(d['x']), float(d['y']), float(d['mag'])
        nb_sep, nb_dmag = d['nb_sep'], d['nb_dmag']
        print(f'  复用缓存 {cache.name}（不联网）')
    else:
        f, fo = open_h5(a.stamp, a.local)
        try:
            mz = float(f['metadata'].attrs[K.MAG_ZERO_KEY])
            img = np.asarray(f['reference/image'][:], float)
            hdr_bytes = bytes(f['reference/header'][()])   # ★ 必须 [()]：切片会抛异常
            mk = (np.asarray(f['reference/mask'][:]).astype(bool)
                  if 'reference/mask' in f else np.zeros(img.shape, bool))
            base = f['baseline/data'][:]
            sid = np.asarray(base['star_id']).astype(np.int64)
            pos = np.flatnonzero(sid == int(a.star))
            if not len(pos):
                raise SystemExit(f'baseline/data 里没有 star_id={a.star}')
            k0 = int(pos[0])
            x, y = float(base['x'][k0]), float(base['y'][k0])
            bx = np.asarray(base['x'], float)
            by = np.asarray(base['y'], float)
            bf = np.asarray(base['flux_base'], float)
            fb = float(bf[k0])
            mag = mz - 2.5 * np.log10(fb) if fb > 0 else float('nan')
            # 同一帧里 6″ 内的所有邻星（像素距离换成角秒）——泄漏到底是谁，
            # 只能从这份星表答，不能靠猜。
            sep_as = np.hypot(bx - x, by - y) * PIX_AS
            near = np.flatnonzero((sep_as > 0.05) & (sep_as <= 6.0))
            order = np.argsort(sep_as[near])
            near = near[order]
            nb_sep = sep_as[near]
            nb_dmag = np.array([(mz - 2.5 * np.log10(bf[j]) - mag)
                                if bf[j] > 0 else np.nan for j in near])
            n_bytes = getattr(fo, 'n_bytes', 0) if fo is not None else 0
            n_req = getattr(fo, 'n_req', 0) if fo is not None else 0
        finally:
            try:
                f.close()
            except Exception:                                         # noqa: BLE001
                pass
            if fo is not None:
                try:
                    fo.close()
                except Exception:                                     # noqa: BLE001
                    pass
        np.savez(cache, image=img, mask=mk.astype(np.uint8), x=x, y=y, mag=mag,
                 nb_sep=nb_sep, nb_dmag=nb_dmag)
        np.save(hdr_file, np.frombuffer(hdr_bytes, dtype=np.uint8))
        print(f'  目标像素 (x={x:.2f}, y={y:.2f})  阵列 {img.shape}  '
              f'坏像素 {int(mk.sum())}')
        print(f'  z_DREAMS = {mag:.2f}')
        if n_req:
            print(f'  远端只读 {n_bytes/1e6:.2f} MB / {n_req} 次 range'
                  f'（缓存 {cache.name}）')

    if len(nb_sep):
        print(f'  6″ 内邻星 {len(nb_sep)} 颗（同帧 baseline，Δmag 相对目标）：')
        for s, dm in list(zip(nb_sep, nb_dmag))[:8]:
            print(f'     {s:5.2f}″   Δz = {dm:+.2f}')
    else:
        print('  6″ 内无邻星')

    marks = []
    if a.mark:
        w = None
        try:
            from astropy.io import fits
            from astropy.wcs import WCS
            if hdr_file.exists():
                hdr_bytes = bytes(np.load(hdr_file))
                print(f'  用缓存 {hdr_file.name}（{len(hdr_bytes)} B，不联网）')
            else:
                f2, fo2 = open_h5(a.stamp, a.local)
                try:
                    hdr_bytes = bytes(f2['reference/header'][()])
                finally:
                    try:
                        f2.close()
                    except Exception:                                 # noqa: BLE001
                        pass
                    if fo2 is not None:
                        try:
                            fo2.close()
                        except Exception:                             # noqa: BLE001
                            pass
                np.save(hdr_file, np.frombuffer(hdr_bytes, dtype=np.uint8))
                print(f'  reference/header 已落盘 {hdr_file.name}（{len(hdr_bytes)} B）')
            w = WCS(fits.Header.fromstring(hdr_bytes))
        except Exception as e:                                        # noqa: BLE001
            # 取不到 header（例如远端限流）时退回线性换算，需提供 --ra/--dec。
            print(f'  reference/header 取不到（{repr(e)[:70]}）→ 退回线性换算')

        swap = False
        if w is not None and a.ra is not None and a.dec is not None:
            p0 = w.all_world2pix([[a.ra, a.dec]], 0)[0]
            q0 = (float(p0[0]), float(p0[1]))
            d_direct = np.hypot(q0[0] - x, q0[1] - y)
            d_swap = np.hypot(q0[1] - x, q0[0] - y)
            swap = d_swap < d_direct
            print(f'  WCS 自检：目标 ({q0[0]:.2f},{q0[1]:.2f}) vs baseline ({x:.2f},{y:.2f})'
                  f'  直残差 {d_direct:.2f} px / 交换轴 {d_swap:.2f} px'
                  f'  → 用{"交换" if swap else "直"}序  残差 {min(d_direct, d_swap):.2f} px')
            if min(d_direct, d_swap) > 3.0:
                print('  !! WCS 与数组索引对不上 3 px 以上，标记位置不可信')

        def to_pix(ra_m, dec_m):
            if w is not None:
                p = w.all_world2pix([[ra_m, dec_m]], 0)[0]
                p1, p2 = float(p[0]), float(p[1])
                return (p2, p1) if swap else (p1, p2)
            if a.ra is None or a.dec is None:
                raise SystemExit('--mark 需要 --ra/--dec（线性换算要目标坐标做基准）')
            de = (ra_m - a.ra) * 3600.0 * float(np.cos(np.radians(a.dec)))
            dn = (dec_m - a.dec) * 3600.0
            return (x - dn / PIX_AS, y + de / PIX_AS)

        for spec in a.mark:
            parts = [s.strip() for s in spec.split(',')]
            ra_m, dec_m, lab = float(parts[0]), float(parts[1]), parts[2]
            col = parts[3] if len(parts) > 3 and parts[3] else '#00E5FF'
            diam = float(parts[4]) if len(parts) > 4 and parts[4] else 1.4
            ha = parts[5] if len(parts) > 5 and parts[5] else 'left'
            dy = float(parts[6]) if len(parts) > 6 and parts[6] else 0.0
            dx = float(parts[7]) if len(parts) > 7 and parts[7] else 0.0
            mx, my = to_pix(ra_m, dec_m)
            sep = float(np.hypot(mx - x, my - y) * PIX_AS)
            marks.append(dict(x=mx, y=my, label=lab, color=col, diam_as=diam,
                              ls='--', dy_as=dy, dx_as=dx, ha=ha))
            print(f'  标记 {lab:<22} ({mx:6.2f},{my:6.2f})  距目标 {sep:.2f}″')

    label = a.label or f'{a.stamp}|{a.star}'
    res = PC.array_chart(
        out_png, img, x, y, PIX_AS, label=label, source='DREAMS z reference',
        z=mag, size_arcsec=a.size, circle_arcsec=a.circle, k_sigma=a.k,
        long_px=a.long_px, row_order='lower', scalebar_arcsec=a.scalebar,
        mask=mk, extra_marks=marks)
    print(f'  → {res["path"]}')
    print(f'     FOV={res["fov_as"]:.0f}"  sky={res["sky"]:.0f}  σ={res["sigma"]:.1f}  '
          f'圈内平均灰阶={res["disp_core"]:.3f}  3px 内峰={res["disp_core3"]:.3f}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
