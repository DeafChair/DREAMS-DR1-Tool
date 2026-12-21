# -*- coding: utf-8 -*-
r"""四张交付图：原始 / 相位 / 按夜拉平 / 拉平后相位（白底黑框，期刊式版式）。

## 为什么另起一层，而不是直接用 fig6 / fig.py

* `fig6.sixpanel` 是**核验板**：六联、每格都有固定标题（含过程量）、灰底图例、
  为"判据可读"服务，不适合当交付图。
* `fig.phase_panel` / `fig.raw_panel` 是**速览小图**：字号 6–7 pt、点色 0.3 灰、
  误差棒全画，缩到报告宽度就糊了。

所以这里只**复用**它们的构件，不重写物理：

  · `fig6.EP_COLORS / MED_COL / DARK` —— 同一套 Okabe–Ito 配色；
  · `fig6._binmedian_err(phase2, mag2)` —— 同一个 20 箱中位 + MAD/√n 误差带；
  · `contracts.phase_of(t_sec, p_min)` —— 相位换算（秒/分钟口径，踩过坑）；
  · `contracts.amp_binned` —— 20 箱振幅（Δz 的定义来源）。

版式是本文件自己定的：白底、黑框、向内刻度、四边都有刻度、字号 12–17。

## 拉平方法（要能一句话说清）

用**按夜减中位**（nightly median）：先把观测按时间空档 > 0.4 d 切成"夜"，
每夜减去该夜自身的中位星等，得到相对星等。理由与本目标的性质直接相关：

  · 目标 P = 38.6 min，一夜里能盖几十个周期，夜内的中位**几乎不含脉动**
    （脉动是零均值的，20 箱中位曲线的中位就是夜中位），所以减中位不会吃掉信号；
  · 而夜间的零点偏差（大气、色项、平场残差）**整夜是常数**，正是要扣的那一项；
  · 不用滑动中位：本目标一夜只有几十点、且 38 min 周期的采样在夜内也不均匀，
    滑动中位窗口一旦短于一个周期就会把脉动本身当零点扣掉（自噬），窗口长了又扣不掉
    夜内漂移。按夜是这两个极端里唯一稳定的选择。
  · 不用共模参考星：这一块的 ensemble 亮星（`pack.cm`）只有 5 颗、且都在 20″–2′ 内，
    它们自己的稳定性没有独立证据；本项目里共模改正只在**同一块内**有意义的场合用，
    这里夜与夜之间才是主要误差源，减中位已经把夜内共同项一起扣掉了。

输出的"相对星等"零点在 0 附近，**不改变**曲线形状，也不改周期。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from dreams import contracts as K
from dreams import fig6 as F6

# 两波段的固定配色（白底可读）：z 蓝、r 朱红
COL = {'z': '#0072B2', 'r': '#D55E00'}
MARK = {'z': 'o', 'r': 's'}
NIGHT_GAP_D = 0.4          # 夜界：相邻观测间隔超过 0.4 d 就断夜
JD_OFF = 2400000.0         # 横轴显示 JD-2400000，刻度仍是 JD，标注里写明


def load_aavso(path):
    """读 `dreams.vstar_export.write_aavso` 写出的 21 列 AAVSO 文件。"""
    jd, mag, merr = [], [], []
    for ln in open(path, encoding='ascii'):
        p = ln.rstrip('\n').split(',')
        if len(p) < 5:
            continue
        jd.append(float(p[0]))
        mag.append(float(p[1]))
        merr.append(float(p[2]))
    return dict(jd=np.array(jd), mag=np.array(mag), merr=np.array(merr))


def nights_of(jd, gap=NIGHT_GAP_D):
    """按时间空档切夜。返回 (night_id, n_nights)。

    不用 floor(JD)：CTIO 的一夜跨 UTC 日期，floor 会把一夜劈成两段，
    两段各扣各的中位 —— 本来要扣的是同一个零点，劈开就等于没扣干净。
    """
    jd = np.asarray(jd, float)
    o = np.argsort(jd)
    nid = np.zeros(len(jd), np.int32)
    k = 0
    for i in range(1, len(o)):
        if jd[o[i]] - jd[o[i - 1]] > gap:
            k += 1
        nid[o[i]] = k
    return nid, int(k + 1)


def flatten_night(jd, mag, gap=NIGHT_GAP_D, min_pts=3):
    """按夜减中位。夜内点数 < min_pts 的夜不参与（中位本身没意义），那些点标 NaN。

    返回 dict(flat, night_id, n_nights, n_used, medians, scatter)
    """
    jd = np.asarray(jd, float)
    mag = np.asarray(mag, float)
    nid, nn = nights_of(jd, gap)
    flat = np.full(len(mag), np.nan)
    med = {}
    for k in range(nn):
        s = nid == k
        if int(s.sum()) < min_pts:
            continue
        m = float(np.median(mag[s]))
        med[k] = m
        flat[s] = mag[s] - m
    ok = np.isfinite(flat)
    sc = (1.4826 * float(np.median(np.abs(flat[ok] - np.median(flat[ok]))))
          if ok.any() else float('nan'))
    return dict(flat=flat, night_id=nid, n_nights=nn,
                n_used=int(sum(int((nid == k).sum()) for k in med)),
                n_bins_used=len(med), medians=med, scatter=sc)


# ── 版式 ─────────────────────────────────────────────────────────
def _frame(ax, xlabel, ylabel, title):
    ax.set_facecolor('white')
    ax.set_xlabel(xlabel, fontsize=15)
    ax.set_ylabel(ylabel, fontsize=15)
    ax.set_title(title, fontsize=16, loc='left', pad=10)
    ax.tick_params(labelsize=13, direction='in', top=True, right=True, length=6,
                   width=1.1)
    for s in ax.spines.values():
        s.set_color('black')
        s.set_linewidth(1.3)
    ax.grid(True, ls=':', lw=0.6, color='#BBBBBB', alpha=0.7)


def _new(w=11.0, h=6.6, dpi=220, ncols=1):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial'],
        'axes.unicode_minus': False,
        'figure.facecolor': 'white', 'savefig.facecolor': 'white',
    })
    # ncols 必须显式给：单格时 plt.subplots() 返回单个 Axes，
    # fig, axes 再 atleast_1d 只有 1 项 —— 两波段会被静默画成一个。
    return plt, plt.subplots(1, ncols, figsize=(w, h), dpi=dpi)


def fig_raw(path, curves, P_min=None, title=''):
    """(a) 原始光变：JD(TDB) – 2 400 000 对星等（反向），两波段同图分色。"""
    plt, (fig, ax) = _new()
    for b, c in curves.items():
        ax.plot(c['jd'] - JD_OFF, c['mag'], MARK[b], ms=3.0, mew=0,
                alpha=0.75, color=COL[b], label=f'{b}   N = {len(c["jd"])}')
    ax.invert_yaxis()
    _frame(ax, 'JD (TDB) − 2 400 000', 'magnitude (mag, brighter up)',
           title or '(a) Raw light curve')
    ax.legend(fontsize=13, frameon=True, framealpha=0.95, edgecolor='black',
              loc='upper right')
    fig.tight_layout()
    fig.savefig(path, dpi=fig.dpi, facecolor='white')
    plt.close(fig)
    return str(path)


def _phase_annot(ax, stats, extra=''):
    lines = [extra] if extra else []
    for b, s in stats.items():
        lines.append(f'{b}:  P = {s["P"]:.6f} min   $\\Delta z$ = {s["dz"]:.3f} mag'
                     f'   N = {s["n"]}')
    ax.text(0.02, 0.03, '\n'.join(lines), transform=ax.transAxes, fontsize=12.5,
            ha='left', va='bottom', color='black',
            bbox=dict(fc='white', ec='black', lw=1.0, alpha=0.95, pad=5.0))


def fig_phase(path, curves, P_min, title='', t0=None):
    """(b) 相位折叠 P，相位 0–1，**两波段各一格**（r 左 / z 右）+ 各自 20 箱中位。

    ★ 为什么分两格而不用一张图分色：r 比 z 暗 1.7 mag，共用一根纵轴时 z 的
      0.2 mag 波形会被压到画面 12% 的高度，等于看不见。分格后各自 autoscale。
    ★ 两波段必须用**同一个 t0**：各自取 jd.min() 会让两条曲线的相位零点错开，
      读者会误以为有真实的颜色相位差。t0 默认取两波段合并后的最早一帧。
    """
    plt, (fig, axes) = _new(w=13.6, h=6.2, ncols=2)
    if t0 is None:
        t0 = float(min(np.min(c['jd']) for c in curves.values()))
    stats = {}
    order = [b for b in ('r', 'z') if b in curves] + [b for b in curves if b not in ('r', 'z')]
    for ax, b in zip(np.atleast_1d(axes), order):
        c = curves[b]
        t_sec = (c['jd'] - t0) * 86400.0
        ph = K.phase_of(t_sec, P_min)
        ax.plot(ph, c['mag'], MARK[b], ms=3.0, mew=0, alpha=0.55, color=COL[b],
                label=f'{len(ph)} points')
        xs, ys, es, ns = F6._binmedian_err(np.concatenate([ph, ph + 1.0]),
                                           np.concatenate([c['mag'], c['mag']]),
                                           nb=20, min_per_bin=3)
        dz = float('nan')
        if len(xs):
            ax.plot(xs, ys, '-', color=F6.DARK, lw=1.7, zorder=5)
            ax.fill_between(xs, ys - es, ys + es, color=F6.DARK, alpha=0.15, lw=0)
            dz = float(np.nanmax(ys) - np.nanmin(ys))
        amp, nbins = K.amp_binned(t_sec, c['mag'], P_min, nbins=20)
        stats[b] = dict(P=P_min, dz=dz if np.isfinite(dz) else float(amp),
                        amp20=float(amp), n=int(len(ph)))
        ax.set_xlim(0, 1)
        ax.invert_yaxis()
        _frame(ax, 'phase', f'{b} (mag)',
               f'{b} band    P = {P_min:.6f} min    $\\Delta z$ = {stats[b]["dz"]:.3f} mag'
               f'    N = {len(ph)}')
        ax.legend(fontsize=12, frameon=True, framealpha=0.95, edgecolor='black',
                  loc='lower right')
    fig.suptitle(title or f'(b) Phase-folded at P = {P_min:.6f} min', fontsize=17,
                 x=0.012, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=fig.dpi, facecolor='white')
    plt.close(fig)
    return str(path), stats


def fig_flat(path, flats, title=''):
    """(c) 按夜拉平后的光变：相对星等对 JD。"""
    plt, (fig, ax) = _new()
    for b, f in flats.items():
        ok = np.isfinite(f['flat'])
        ax.plot(f['jd'][ok] - JD_OFF, f['flat'][ok], MARK[b], ms=3.0, mew=0,
                alpha=0.75, color=COL[b],
                label=f'{b}   N = {int(ok.sum())}   nights = {f["n_bins_used"]}')
    ax.axhline(0.0, color='black', lw=1.0, ls='--', zorder=1)
    _frame(ax, 'JD (TDB) − 2 400 000', 'relative magnitude (mag)',
           title or '(c) Nightly-median flattened')
    ax.legend(fontsize=13, frameon=True, framealpha=0.95, edgecolor='black',
              loc='upper right')
    fig.tight_layout()
    fig.savefig(path, dpi=fig.dpi, facecolor='white')
    plt.close(fig)
    return str(path)


def fig_flat_phase(path, flats, P_min, title='', t0=None):
    """(d) 拉平后的相位折叠，同一个 P、同一个 t0（理由见 fig_phase）。"""
    plt, (fig, axes) = _new(w=13.6, h=6.2, ncols=2)
    if t0 is None:
        t0 = float(min(np.min(f['jd']) for f in flats.values()))
    stats = {}
    order = [b for b in ('r', 'z') if b in flats] + [b for b in flats if b not in ('r', 'z')]
    for ax, b in zip(np.atleast_1d(axes), order):
        f = flats[b]
        ok = np.isfinite(f['flat'])
        jd, m = f['jd'][ok], f['flat'][ok]
        t_sec = (jd - t0) * 86400.0
        ph = K.phase_of(t_sec, P_min)
        ax.plot(ph, m, MARK[b], ms=3.0, mew=0, alpha=0.55, color=COL[b],
                label=f'{len(ph)} points')
        xs, ys, es, ns = F6._binmedian_err(np.concatenate([ph, ph + 1.0]),
                                           np.concatenate([m, m]), nb=20,
                                           min_per_bin=3)
        dz = float('nan')
        if len(xs):
            ax.plot(xs, ys, '-', color=F6.DARK, lw=1.7, zorder=5)
            ax.fill_between(xs, ys - es, ys + es, color=F6.DARK, alpha=0.15, lw=0)
            dz = float(np.nanmax(ys) - np.nanmin(ys))
        stats[b] = dict(P=P_min, dz=dz, n=int(len(ph)), nights=f['n_bins_used'])
        ax.axhline(0.0, color='black', lw=1.0, ls='--', zorder=1)
        ax.set_xlim(0, 1)
        _frame(ax, 'phase', f'{b} (relative mag)',
               f'{b} band    P = {P_min:.6f} min    $\\Delta z$ = {dz:.3f} mag'
               f'    N = {len(ph)}    nights = {f["n_bins_used"]}')
        ax.legend(fontsize=12, frameon=True, framealpha=0.95, edgecolor='black',
                  loc='lower right')
    fig.suptitle(title or f'(d) Flattened phase-folded at P = {P_min:.6f} min',
                 fontsize=17, x=0.012, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=fig.dpi, facecolor='white')
    plt.close(fig)
    return str(path), stats


NIGHT_COLORS = ('#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00',
                '#56B4E9', '#8C564B', '#7B3294', '#4D9221', '#B2182B',
                '#1F77B4', '#FF7F0E')


def fig_night_zeropoints(path, flats, title=''):
    """(c) 每夜零点点位图：横轴夜序号，纵轴该夜被减掉的中位星等。

    这张图是"拉平"这件事的账本：图上每一点就是 (a)(b)(d) 里对应那一夜被减掉的数。
    纵轴保持星等方向（反向）—— 值越大＝那一夜整体越暗。
    """
    plt, (fig, ax) = _new(w=11.6, h=6.4)
    for b, f in flats.items():
        ks = sorted(f['medians'])
        x = np.arange(len(ks))
        y = np.array([f['medians'][k] for k in ks])
        n = np.array([int((f['night_id'] == k).sum()) for k in ks])
        ax.plot(x, y, MARK[b] + '-', ms=9, lw=1.6, color=COL[b], alpha=0.9,
                label=f'{b}   nights = {len(ks)}   span = {y.max()-y.min():.3f} mag')
        for xi, yi, ni in zip(x, y, n):
            ax.annotate(f'{ni}', (xi, yi), textcoords='offset points', xytext=(0, 9),
                        ha='center', fontsize=9, color=COL[b])
    ax.invert_yaxis()
    _frame(ax, 'night index (in time order)', 'night zero point (mag)',
           title or '(c) Per-night zero points that were subtracted')
    ax.legend(fontsize=12.5, frameon=True, framealpha=0.95, edgecolor='black',
              loc='lower right')
    ax.text(0.015, 0.975, 'number above each point = points in that night',
            transform=ax.transAxes, fontsize=11, va='top', color='#333333')
    fig.tight_layout()
    fig.savefig(path, dpi=fig.dpi, facecolor='white')
    plt.close(fig)
    return str(path)


def fig_flat_nights(path, flats, title=''):
    """(d) 拉开夜色的拉平光变：同一张图上每夜一种颜色，看夜里之间还剩多少残余。"""
    plt, (fig, ax) = _new(w=12.6, h=6.6)
    for b, f in flats.items():
        ks = sorted(f['medians'])
        for i, k in enumerate(ks):
            s = f['night_id'] == k
            ok = s & np.isfinite(f['flat'])
            if not ok.any():
                continue
            jd0 = float(np.median(f['jd'][s]))
            ax.plot(f['jd'][ok] - JD_OFF, f['flat'][ok], MARK[b], ms=3.4, mew=0,
                    alpha=0.85, color=NIGHT_COLORS[i % len(NIGHT_COLORS)],
                    label=f'{b}  night {i}  JD {jd0:.2f}  N={int(ok.sum())}')
    ax.axhline(0.0, color='black', lw=1.0, ls='--', zorder=1)
    _frame(ax, 'JD (TDB) − 2 400 000', 'relative magnitude (mag)',
           title or '(d) Flattened light curve, coloured by night')
    ax.legend(fontsize=8.6, ncol=2, frameon=True, framealpha=0.95,
              edgecolor='black', loc='upper right', handlelength=1.2,
              columnspacing=0.8, labelspacing=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=fig.dpi, facecolor='white')
    plt.close(fig)
    return str(path)
