# -*- coding: utf-8 -*-
"""出图：单颗四联 + 分页宫格。

口径纪律：
  · 相位图画**两个周期**（相位轴 −1 ~ +1），与 VStar phasePlot 默认一致
  · 振幅曲线用 20 箱中位（C4），不用 p95-p5
  · 出图用 fig_mask（宽松，保留更多点）；LS 用 ls_mask（严格）—— 两层不许混
  · 光变点用全量有效点，只掩掉 NaN，不套 LS 的 snr 门槛（否则图上空白）
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from . import contracts as K

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def _style(ax, title='', xlabel='', ylabel=''):
    ax.set_title(title, fontsize=8)
    ax.set_xlabel(xlabel, fontsize=7)
    ax.set_ylabel(ylabel, fontsize=7)
    ax.tick_params(labelsize=6)
    ax.grid(alpha=0.25, lw=0.3)


def phase_panel(ax, t, mag, emag, P_min, title='', nbins=K.AMP_NBINS, two_cycle=True,
                epoch_at_min=False):
    """相位图：相位轴 −1~+1（两个周期），叠 20 箱中位曲线。

    t 是**秒**，P_min 是**分钟** —— 统一交给 contracts.phase_of 换算。

    epoch_at_min=True 时把相位零点挪到**极小**（最暗那一箱的中心）：
    contracts.phase_of 的零点本来是首帧，没有物理意义；已知 BLAP 图
    （例如 OGLE-BLAP-019）惯例把 0 定在谷底，对齐了才能直接比波形。
    """
    ph = K.phase_of(t, P_min)
    if epoch_at_min:
        # 用两倍箱数定位谷，比直接用 nbins 细一倍，避免整箱跨越谷底
        _b = np.linspace(0, 1, nbins * 2 + 1)
        _k = np.digitize(ph, _b) - 1
        _x, _y = [], []
        for _i in range(nbins * 2):
            _s = _k == _i
            if _s.sum() >= K.AMP_MIN_PER_BIN:
                _x.append((_b[_i] + _b[_i + 1]) / 2)
                _y.append(np.median(mag[_s]))
        if _x:
            ph = (ph - _x[int(np.argmax(_y))]) % 1.0
    amp, nb = K.amp_binned(t, mag, P_min, nbins=nbins)
    if two_cycle:
        ex = np.concatenate([ph - 1.0, ph, ph + 1.0])
        ey = np.tile(mag, 3)
        ee = np.tile(emag, 3)
    else:
        ex, ey, ee = ph, mag, emag
    ax.errorbar(ex, ey, yerr=ee, fmt='.', ms=1.4, lw=0.25, alpha=0.35,
                color='0.35', rasterized=True)
    bins = np.linspace(0, 1, nbins + 1)
    idx = np.digitize(ph, bins) - 1
    bx, by = [], []
    for b in range(nbins):
        s = idx == b
        if s.sum() >= K.AMP_MIN_PER_BIN:
            bx.append((bins[b] + bins[b + 1]) / 2)
            by.append(np.median(mag[s]))
    if bx:
        bx = np.array(bx)
        by = np.array(by)
        for off in ((-1, 0, 1) if two_cycle else (0,)):
            ax.plot(bx + off, by, '-', color='crimson', lw=1.5, zorder=5)
    lo, hi = np.percentile(mag, [1, 99])
    pad = max((hi - lo) * 0.15, 0.02)
    ax.set_ylim(hi + pad, lo - pad)
    if two_cycle:
        ax.set_xlim(-1.0, 1.0)
    else:
        ax.set_xlim(0, 1)
    ttl = title if title else f'P={P_min * K.DAYS_PER_MIN:.5f} d（{P_min:.2f} min）'
    if np.isfinite(amp):
        ttl += f'  amp20={amp:.3f} ({nb}箱)'
    _style(ax, ttl, 'phase（两周期）' if two_cycle else 'phase', 'mag')


def raw_panel(ax, t, mag, emag, title=''):
    """原始光变（按天，便于看 epoch 分段）。"""
    td = (t - t.min()) / 86400.0
    ax.errorbar(td, mag, yerr=emag, fmt='.', ms=1.2, lw=0.2, alpha=0.5,
                color='0.3', rasterized=True)
    lo, hi = np.percentile(mag, [1, 99])
    pad = max((hi - lo) * 0.15, 0.02)
    ax.set_ylim(hi + pad, lo - pad)
    _style(ax, title, 'days since first frame', 'mag')


def single_figure(block, star_idx, P_min, out_path, extra='', dpi=110, epoch_at_min=False):
    """单颗三联图：原始光变 / 相位(P) / 相位(2P)。"""
    lc = block.lightcurve(star_idx, mode='fig')
    if lc is None or len(lc['t']) == 0:
        return None
    t, mag, emag = lc['t'], lc['mag'], lc['emag']
    sid = int(block.star_ids[star_idx])

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    raw_panel(axes[0], t, mag, emag, f'{block.stamp}|{sid}  N={len(t)}')
    phase_panel(axes[1], t, mag, emag, P_min,
                f'P={P_min * K.DAYS_PER_MIN:.5f} d（{P_min:.2f} min）',
                epoch_at_min=epoch_at_min)
    phase_panel(axes[2], t, mag, emag, P_min * 2.0,
                f'2P={P_min * 2 * K.DAYS_PER_MIN:.5f} d（{P_min * 2:.2f} min）',
                epoch_at_min=epoch_at_min)
    sub = f'z={np.median(mag):.2f}  ra={block.ra[star_idx]:.5f} dec={block.dec[star_idx]:.5f}'
    if extra:
        sub += f'  {extra}'
    fig.suptitle(sub, fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def _manifest_entry(stamp, band='z'):
    """在 manifest.json 里找到某块的远程条目（url/size）。"""
    import json
    p = K.MANIFEST
    if not p.exists():
        return None
    try:
        man = json.loads(p.read_text(encoding='utf-8'))
    except Exception:                                     # noqa: BLE001
        return None
    tail = f'lc_{stamp}_{band}.h5'
    for x in man.get('files', []):
        if str(x.get('path', '')).endswith(tail):
            return x
    return None


def block_for_star(stamp, star_id, band='z', allow_remote=True):
    """拿到一个**只含目标星**的 Block + 它的行号。返回 (Block|None, idx)。

      实测 block 表 3,904 块里 1,840 块是 COMPUTED（h5 已删）⇒ 主线出图整条链是死的，

    三级回退，顺序不许换（越靠前越省）：
      ① npz 本地缓存（E 盘 NVMe，0 请求）
      ② 本地 lc_*.h5（若还在）
      ③ 远程 HTTP Range 单颗读（`remoteh5.remote_block`，实测 1–3 MB / 4 s）
    """
    from . import npzcache as C
    b = None
    try:
        b = C.Block(stamp, band)
    except Exception:                                     # noqa: BLE001
        b = None
    if b is not None:
        ids = np.asarray(b.star_ids)
        hit = np.flatnonzero(ids == int(star_id))
        if len(hit):
            return b, int(hit[0])
        return None, -1                                   # 块在，但这颗星不在里面
    if not allow_remote:
        return None, -1
    ent = _manifest_entry(stamp, band)
    if ent is None:
        return None, -1
    from . import remoteh5 as R
    b = R.remote_block(ent['url'], ent['size'], int(star_id), stamp=stamp, band=band)
    return b, 0


def figure_one(stamp, star_id, P_min, out_path, band='z', extra='', dpi=110,
               allow_remote=True, epoch_at_min=False):
    """单颗三联图（远程可跑）：本地缓存 → 本地 h5 → HTTP Range，任一条通了就出图。

    与 `single_figure(block, idx, ...)` 的关系：那个是"块已经在手上"时的底层，
    这个是"只有 stamp|star_id"时的入口。主线 `dreams_cli` 与 `dreams_gui` 都该走这里，
    免得再因为"h5 被删了"整条出图链哑掉。
    """
    b, k = block_for_star(stamp, star_id, band=band, allow_remote=allow_remote)
    if b is None:
        return None
    try:
        return single_figure(b, k, P_min, out_path, extra=extra, dpi=dpi,
                             epoch_at_min=epoch_at_min)
    finally:
        del b


def grid_pages(cand_df, per_page=20, ncol=4, out_dir=None, tag='page', dpi=120,
               max_pages=None, sort_by='power'):
    """分页宫格：每页 per_page 颗，按 power 降序。"""
    from . import npzcache as C
    out_dir = Path(out_dir or K.FIG_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = cand_df.sort_values(sort_by, ascending=False).reset_index(drop=True)
    if max_pages:
        df = df.head(per_page * max_pages)
    pages = (len(df) + per_page - 1) // per_page
    nrow = int(np.ceil(per_page / ncol))
    made = []
    for pg in range(pages):
        chunk = df.iloc[pg * per_page:(pg + 1) * per_page]
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 2.8 * nrow))
        axes = np.atleast_1d(axes).ravel()
        cache = {}
        for ax, (_, r) in zip(axes, chunk.iterrows()):
            st = r['stamp']
            if st not in cache:
                try:
                    cache[st] = C.Block(st, 'z')
                except Exception:
                    cache[st] = None
            b = cache[st]
            if b is None:
                ax.axis('off')
                continue
            k = int(np.where(b.star_ids == int(r['star_id']))[0][0]) \
                if (b.star_ids == int(r['star_id'])).any() else -1
            if k < 0:
                ax.axis('off')
                continue
            lc = b.lightcurve(k, mode='fig')
            if lc is None or len(lc['t']) == 0:
                ax.axis('off')
                continue
            ttl = (f"{r['stamp'][-11:]}|{int(r['star_id'])} {r['band_grp']} "
                   f"P={r['P_min'] * K.DAYS_PER_MIN:.5f} d\n"
                   f"pw={r['power']:.2f} z={r['zmag']:.2f}")
            if 'known' in r and isinstance(r['known'], str) and r['known']:
                ttl += f' K:{r["known"][:12]}'
            phase_panel(ax, lc['t'], lc['mag'], lc['emag'], r['P_min'], ttl)
        for ax in axes[len(chunk):]:
            ax.axis('off')
        fig.suptitle(f'{tag} page {pg+1}/{pages}  (sorted by {sort_by})', fontsize=10)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fp = out_dir / f'{tag}_{pg+1:02d}.png'
        fig.savefig(fp, dpi=dpi)
        plt.close(fig)
        made.append(fp)
        print(f'  -> {fp.name}')
        for b in cache.values():
            del b
    return made
