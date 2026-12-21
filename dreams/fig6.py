# -*- coding: utf-8 -*-
"""标准六联图（单目标核验用）。版式固定，不给调用方留"自由发挥"的余地。

## 为什么要有这一份

那是**我们对话里的说法**，不是天体信息。图一旦发出去或贴进申报包，这种句子既不合规也
不好看。这里把版式钉死成期刊风格：

  · 六个面板标题只写**观测量**（波段、样本、周期、振幅），不写"重定/库值/见正文"
    这类过程叙述；周期溯源一律进 md/JSON，不进图。
  · 面板编号 (a)–(f) 直接放在标题行首，不再另贴字母（少一处错位）。
  · 相位图固定画**两个周期**（与 VStar phasePlot 默认一致）。
    并把 A2/A1 写进图例标题，让形状可读、不靠眼。
  · 配色固定 Okabe–Ito（色盲友好），中英文共用同一套版式，只换文案表。

用法

    from dreams.fig6 import sixpanel
    png, m = sixpanel(out_png, mjd, mag, P, P_err, ra, dec, zmag, ps1_png,
                      lang='en', coh=0.98)
"""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.patches import Circle                             # noqa: E402

EP_COLORS = ('#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9')
MED_COL = '#B2182B'
DARK = '#1A1A1A'

TXT = {
    'en': dict(
        x_mjd='MJD (TDB, heliocentric light-time corrected)', y_mag='$z$ (mag)',
        p_light='(a) Light curve, coloured by observing epoch',
        p_night='(b) Best-sampled night',
        x_night='Time from MJD {mjd:.3f} (h)',
        p_fold1='(c) Phase-folded at $P$ = {p:.5f} min',
        p_fold2='(d) Phase-folded at $2P$ = {p:.5f} min',
        x_phase='Phase', y_phase='$z$ (mag)',
        p_gls='(e) Generalised Lomb–Scargle periodogram',
        p_gls_w='(e) Weighted GLS periodogram (same estimator that fixed $P$)',
        p_gls_now='(e) Unweighted Schuster periodogram (no $\\sigma$ given)',
        x_freq='Frequency (d$^{-1}$)', y_pow='GLS power',
        zoom='alias structure',
        peak_top='highest peak in this panel: {p:.4f} min',
        peak_diff='(not the adopted $P$ — dashed line)',
        night_pts='measured', night_model='20-bin median folded at $P$',
        night_note='N={n}, {span:.1f} h, $\\sigma$={e:.3f} mag',
        night_note_noe='N={n}, {span:.1f} h',
        p_ps1='(f) PS1 $griy$ colour composite',
        ps1_note='20$^{\\prime\\prime}$ field; red circle = 2$^{\\prime\\prime}$',
        legend_med='20-bin median', legend_ratio='A2/A1 = {r:.2f}',
        legend_model='3-harmonic fit', legend_ep='observing epoch (point colour)',
        sup='{name}   $z$ = {zmag:.2f}   $P$ = {p:.5f} ± {e:.5f} min   '
            '$\\Delta z$ = {amp:.2f} mag   $N$ = {n}',
        sub='DREAMS DR1 $z$ band   ·   {nep} epochs over {base:.1f} d   ·   '
            'phase coherence {coh:.2f}'),
    'zh': dict(
        x_mjd='MJD（TDB，已做光行时改正）', y_mag='z 星等',
        p_light='(a) 光变曲线（按观测 epoch 上色）',
        p_night='(b) 采样最密的夜',
        x_night='距 MJD {mjd:.3f} 的时间（h）',
        p_fold1='(c) 相位折叠  P = {p:.5f} min',
        p_fold2='(d) 相位折叠  2P = {p:.5f} min',
        x_phase='相位（两周期）', y_phase='z 星等',
        p_gls='(e) 广义 Lomb–Scargle 周期图',
        p_gls_w='(e) 加权 GLS 周期图（与定周期同口径）',
        p_gls_now='(e) 未加权周期图（缺单点误差，与定周期不同口径）',
        x_freq='频率（1/d）', y_pow='GLS 功率',
        zoom='混叠结构',
        peak_top='本面板最高峰：{p:.4f} min',
        peak_diff='（非选定周期，见红虚线）',
        night_pts='实测点', night_model='按 P 折叠的 20 箱中位',
        night_note='N={n}，{span:.1f} h，σ={e:.3f} 等',
        night_note_noe='N={n}，{span:.1f} h',
        p_ps1='(f) PS1 griy 彩色合成',
        ps1_note='视场 20″；红圈 2″',
        legend_med='20 箱中位', legend_ratio='A2/A1 = {r:.2f}',
        legend_model='3 阶谐波拟合', legend_ep='观测 epoch（点的颜色）',
        sup='{name}   z = {zmag:.2f}   P = {p:.5f} ± {e:.5f} min   '
            'Δz = {amp:.2f} mag   N = {n}',
        sub='DREAMS DR1 z 波段   ·   {nep} 个 epoch，基线 {base:.1f} d   ·   '
            '相位相干度 {coh:.2f}'),
}


def _setup_style(lang):
    fam = (['Microsoft YaHei', 'SimHei', 'DejaVu Sans'] if lang == 'zh'
           else ['DejaVu Sans', 'Arial', 'Helvetica'])
    plt.rcParams.update({
        'font.sans-serif': fam, 'font.family': 'sans-serif',
        'axes.unicode_minus': False, 'axes.linewidth': 0.9,
        'axes.labelsize': 10.5, 'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5,
        'legend.fontsize': 8.5, 'legend.frameon': False,
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.top': True, 'ytick.right': True,
    })


def jname(ra, dec):
    """JHHMMSS.ss±DDMMSS.s（VSX / 申报常用写法）。"""
    h = ra / 15.0
    hh, mm = int(h), int((h - int(h)) * 60)
    ss = (h - hh - mm / 60) * 3600
    sgn = '+' if dec >= 0 else '-'
    d = abs(dec)
    dd, dm = int(d), int((d - int(d)) * 60)
    ds = (d - dd - dm / 60) * 3600
    return f'J{hh:02d}{mm:02d}{ss:05.2f}{sgn}{dd:02d}{dm:02d}{ds:04.1f}'


def _epochs(mjd, gap_days=30.0):
    """按空档 > gap_days 切 epoch（DREAMS 的 40–62 d 空档，30 d 落在中间）。"""
    day = np.floor(mjd).astype(int)
    uniq = np.unique(day)
    seg, segs = 1, []
    for i, u in enumerate(uniq):
        if i > 0 and (u - uniq[i - 1]) > gap_days:
            seg += 1
        segs.append(seg)
    night_seg = dict(zip(uniq.tolist(), segs))
    return np.array([night_seg[int(u)] for u in day]), uniq


def _binmedian(phase2, mag2, nb=40, min_per_bin=3):
    edges = np.linspace(0, 2, nb + 1)
    ib = np.clip(np.digitize(phase2, edges) - 1, 0, nb - 1)
    xs, ys = [], []
    for j in range(nb):
        sel = ib == j
        if sel.sum() >= min_per_bin:
            xs.append((edges[j] + edges[j + 1]) / 2)
            ys.append(float(np.median(mag2[sel])))
    return np.array(xs), np.array(ys)


def _binmedian_err(phase2, mag2, nb=40, min_per_bin=5):
    """20 箱中位 + 每箱的噪声（1.4826·MAD/√n）。

      而是**每箱只有 1–3 个点**时中位线自己就被噪声推着走，肉眼看像结构。
      所以：点少于 min_per_bin 的箱不画；有点的箱配一条 ±噪声 带。
      这样"哪里有结构、哪里是噪声"在图上直接可读，不用猜。
    """
    edges = np.linspace(0, 2, nb + 1)
    ib = np.clip(np.digitize(phase2, edges) - 1, 0, nb - 1)
    xs, ys, es, ns = [], [], [], []
    for j in range(nb):
        sel = ib == j
        n = int(sel.sum())
        if n >= min_per_bin:
            v = np.asarray(mag2[sel], float)
            mad = 1.4826 * float(np.median(np.abs(v - np.median(v))))
            xs.append((edges[j] + edges[j + 1]) / 2)
            ys.append(float(np.median(v)))
            es.append(mad / np.sqrt(max(n, 1)))
            ns.append(n)
    return np.array(xs), np.array(ys), np.array(es), np.array(ns)


def _phase_of_max(ph, mag, nb=20, min_per_bin=3):
    """最亮（星等最小）处的相位，0..1。20 箱中位 + 抛物线插值。

    为什么不用一阶谐波相位定零点：谐波相位是"整条正弦"的零点，而实际波形常常
    不对称（峰宽谷窄，本例 A2/A1 = 0.26 就是这种）。人眼在图 (c) 上认的"最高位"
    是中位曲线的极值位置，与谐波零点会差十几度相位 —— 要对齐得让人看着舒服，
    就得按中位曲线来。

    环绕处理：极值在首/尾箱时用 (i-1) % n 与 (i+1) % n 取邻箱；
    只有三个箱确实等距（相差一个箱宽）时才做抛物线插值，否则退回箱中心。
    """
    idx = np.clip((np.asarray(ph) * nb).astype(int), 0, nb - 1)
    xs, ys = [], []
    for k in range(nb):
        m = idx == k
        if int(m.sum()) >= min_per_bin:
            xs.append((k + 0.5) / nb)
            ys.append(float(np.median(np.asarray(mag)[m])))
    if len(xs) < 5:
        return 0.0
    xs = np.asarray(xs)
    ys = np.asarray(ys)
    n = len(xs)
    i = int(np.argmin(ys))
    step = 1.0 / nb
    x0, x1, x2 = xs[(i - 1) % n], xs[i], xs[(i + 1) % n]
    y0, y1, y2 = ys[(i - 1) % n], ys[i], ys[(i + 1) % n]
    if abs(x2 - x0 - 2 * step) > 0.25 * step:      # 邻箱不连续（有空箱），别插值
        return float(x1)
    denom = y0 - 2 * y1 + y2
    if abs(denom) < 1e-12:
        return float(x1)
    delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
    return float((x1 + delta * step) % 1.0)


def sixpanel(out_png, mjd, mag, P, P_err, ra, dec, zmag, ps1_png=None,
             lang='en', coh=None, dpi=150, ps1_fov=20.0, emag=None,
             show_model=True, fold_zoom=False, phase_zero='max'):
    """画标准六联图（六联核验板）。返回 (png 路径, 度量 dict)。

    mjd/mag  ：已做光行时改正的时间轴（天）与 z 星等，等长、无 NaN
    P/P_err  ：周期（分钟）与 1σ 误差
    ps1_png  ：本地 PS1 彩图（None → 该面板注明不可用）
    coh      ：基波相位相干度（None → 不写进副标题）
    emag     ：单点测光误差；给了才用**加权**周期图（与管道 ls_peaks 同口径）。
               不是同一个统计量 —— 实测目标 6 颗里 2 颗的"最高峰"会随权重翻转
               （J174843：加权选 10.029 / 不加权选 9.888）。不给 emag 时退回未加权，
               并在面板标题里注明。
    show_model：在 (c)(d) 上叠 1–3 阶谐波拟合线（默认开）。
               但不告诉你"波形是不是正弦 / 是不是双峰"。参数化模型线补的就是这个：
               二次谐波明显时，模型线在 P 折叠上直接呈现双峰 —— 这正是识别
               "nterms=2 把峰挪到 2P"的可视化判据。模型系数与 A2/A1 同源。
    fold_zoom：把 (c)(d) 的纵轴收到 1–99 百分位（默认 **False**，不改现有版式）。
               ★ 为什么需要它：实测 14303（CONFIRMED，A1=0.103 mag）的折叠面板
               纵轴被少数 mag≈24 的离群点撑到 6 mag 跨度，于是 0.1–0.2 mag 的波形
               —— 包括刚加上的模型线 —— 只占纵轴 2–3%，肉眼等于看不见。
               打开后 (a)(b) 仍是全貌，(c)(d) 聚焦在信号上。默认关是因为它改变了
    phase_zero：相位零点放哪。
               'max'（默认）：对齐到**最亮**的那一相位（星等极小），即把图上的最高位
                   搬到 phase = 0 / 1 / 2（折叠图画两周期，所以极值落在中央）。
                   看着偏在一侧，对齐后居中。
               'none' / 0.0：保持原始零点（(t − t.min()) 起算）。
               浮点数：按给定的相位偏移量平移。
    """
    _setup_style(lang)
    T = TXT[lang]
    mjd = np.asarray(mjd, float)
    mag = np.asarray(mag, float)
    if len(mjd) != len(mag):
        raise ValueError('mjd 与 mag 长度不一致')
    emag_use = None
    if emag is not None:
        _e = np.asarray(emag, float)
        if len(_e) == len(mjd) and np.all(np.isfinite(_e)) and np.all(_e > 0):
            emag_use = _e
    base = float(np.ptp(mjd))
    seg_pt, uniq = _epochs(mjd)
    nep = int(seg_pt.max())
    day = np.floor(mjd).astype(int)

    ph = ((mjd - mjd.min()) * 1440.0 / P) % 1.0
    # 相位零点：默认对齐到极大（最亮 = 星等最小），让极值落在折叠图的中央。
    if phase_zero == 'max':
        _ph_off = _phase_of_max(ph, mag)
    elif isinstance(phase_zero, (int, float)):
        _ph_off = float(phase_zero) % 1.0
    else:
        _ph_off = 0.0
    if _ph_off:
        ph = (ph - _ph_off) % 1.0
    y0 = mag - mag.mean()
    harm = []
    harm_ab = []                     # (a_n, b_n)，供 (c)(d) 叠模型线；与 harm 同源
    for n in (1, 2, 3):
        a = 2 * np.sum(y0 * np.cos(2 * np.pi * n * ph)) / len(y0)
        b = 2 * np.sum(y0 * np.sin(2 * np.pi * n * ph)) / len(y0)
        harm.append(float(np.hypot(a, b)))
        harm_ab.append((float(a), float(b)))
    _mean_mag = float(mag.mean())

    def _harm_model(phase, mean_mag=_mean_mag):
        """1–3 阶调和模型。系数与 harm/A2A1 完全同源，不另立一套拟合。"""
        p_ = np.asarray(phase, dtype=np.float64)
        y = np.full(p_.shape, float(mean_mag))
        for k, (a_k, b_k) in enumerate(harm_ab, 1):
            y = y + a_k * np.cos(2 * np.pi * k * p_) + b_k * np.sin(2 * np.pi * k * p_)
        return y

    # 周期图：格点 = 独立频点 ×3（过采样），上限 6 万点
    # ★ 单位：Band.f_lo/f_hi 是 **μHz**，进 np.cos 前必须 ×1e-6 变 Hz。

    from . import contracts as K
    band = next((b for b in K.BANDS if b.p_min <= P <= b.p_max), K.BANDS[0])
    f_lo, f_hi = band.f_lo * 1e-6, band.f_hi * 1e-6          # Hz
    tt = (mjd - mjd.min()) * 86400.0
    nf = int(min(60000, max(2000, (f_hi - f_lo) * base * 86400.0 * 3)))
    fs = np.linspace(f_lo, f_hi, nf)

    #     wy = w*y ; pw = (wy@cos)² + (wy@sin)² ; den = w.sum() * Σ(w*y²)
    #   y 用加权均值扣除。旧版是不加权的 (a²+b²)/(N·Σy²)，权重一换排序就翻，
    #   图上标的"最高峰"和程序实际采用的周期会对不上。
    if emag_use is not None:
        w = 1.0 / np.square(emag_use)
        w = w / w.sum()
        y0 = mag - float((w * mag).sum())
        den = float(w.sum()) * float((w * y0 * y0).sum())
        yw = w * y0
    else:
        y0 = mag - mag.mean()
        den = len(y0) * float(y0 @ y0)
        yw = y0
    pw = np.empty(nf)
    for i in range(0, nf, 2000):
        arg = 2 * np.pi * fs[i:i + 2000, None] * tt[None, :]
        a = np.cos(arg) @ yw
        b = np.sin(arg) @ yw
        pw[i:i + 2000] = (a * a + b * b) / den
    f_cd = fs * 86400.0
    f0 = 1440.0 / P

    fig = plt.figure(figsize=(13.2, 11.2), dpi=dpi)
    gs = fig.add_gridspec(3, 2, hspace=0.40, wspace=0.22,
                          left=0.075, right=0.975, top=0.885, bottom=0.065)
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_c, ax_d = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    ax_e, ax_f = fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])

    # (a)
    for s in np.unique(seg_pt):
        m = seg_pt == s
        lo, hi = int(day[m].min()), int(day[m].max())
        ax_a.plot(mjd[m], mag[m], 'o', ms=2.4, mew=0, alpha=0.85,
                  color=EP_COLORS[(s - 1) % len(EP_COLORS)],
                  label=f'E{int(s)}  {lo}–{hi}')
    ax_a.invert_yaxis()
    ax_a.set_xlabel(T['x_mjd'])
    ax_a.set_ylabel(T['y_mag'])
    ax_a.set_title(T['p_light'], loc='left')
    ax_a.legend(loc='lower right', ncol=2, handletextpad=0.2, columnspacing=0.8)

    # (b)
    best = max((np.flatnonzero(day == u) for u in np.unique(day)), key=len)
    hrs = (mjd[best] - mjd[best].min()) * 24.0
    ax_b.plot(hrs, mag[best], 'o', ms=3.4, mew=0, color=EP_COLORS[0], alpha=0.9,
              label=T['night_pts'])

    #   为什么必须加：面板(b) 的纵轴跨度天然是"整夜散布"（0.4–1.1 mag），而周期信号
    #   只有 0.05–0.25 mag —— 肉眼在散点里永远分不出哪个是脉动。实测四颗对照：
    #   真信号（目标 A / 目标 C）单夜在该周期处的拟合振幅只有 0.006 / 0.012 mag，
    #   而伪影带候选反倒有 0.074 mag。所以"单夜看着有节奏"不是判据，
    #   必须让"红带有多厚"直接可读。
    _ib = np.clip(np.digitize(ph % 1.0, np.linspace(0, 1, 21)) - 1, 0, 19)
    _xs = np.array([(k + 0.5) / 20.0 for k in range(20) if (_ib == k).sum() >= 3])
    _ys = np.array([np.median(mag[_ib == k]) for k in range(20) if (_ib == k).sum() >= 3])
    if len(_xs) >= 4:
        ax_b.plot(hrs, np.interp(ph[best] % 1.0, _xs, _ys), '.', ms=1.7,
                  color=MED_COL, alpha=0.5, rasterized=True, label=T['night_model'])
    ax_b.invert_yaxis()
    ax_b.set_xlabel(T['x_night'].format(mjd=float(mjd[best].min())))
    ax_b.set_ylabel(T['y_mag'])
    _span_h = float(np.ptp(hrs))
    _e_med = float(np.median(emag_use[best])) if emag_use is not None else float('nan')
    _note = (T['night_note'].format(n=len(best), span=_span_h, e=_e_med)
             if np.isfinite(_e_med) else T['night_note_noe'].format(n=len(best), span=_span_h))
    ax_b.set_title(f"{T['p_night']}  ({_note})", loc='left')
    ax_b.legend(loc='best', ncol=2, handletextpad=0.2, columnspacing=0.8,
                markerscale=1.2, fontsize=7.5)

    # (c) 1P：点按 epoch 上色 + 20 箱中位
    ph2 = np.concatenate([ph, ph + 1.0])
    m2 = np.concatenate([mag, mag])
    s2 = np.concatenate([seg_pt, seg_pt])
    _h_ep = []
    for s in np.unique(seg_pt):
        m = s2 == s
        _ln, = ax_c.plot(ph2[m], m2[m], 'o', ms=2.2, mew=0, alpha=0.55,
                         color=EP_COLORS[(s - 1) % len(EP_COLORS)], label=f'E{int(s)}')
        _h_ep.append(_ln)
    xs, ys, es, ns = _binmedian_err(ph2, m2)
    ax_c.fill_between(xs, ys - es, ys + es, color=MED_COL, alpha=0.22, lw=0, zorder=2)
    _ln_med, = ax_c.plot(xs, ys, '-', color=MED_COL, lw=1.7, label=T['legend_med'],
                         zorder=3)
    _h_sig = [_ln_med]
    if show_model:
        _pgc = np.linspace(0.0, 2.0, 481)
        _ln_mod, = ax_c.plot(_pgc, _harm_model(_pgc), '-', color=DARK, lw=1.05, alpha=0.9,
                             zorder=4, label=T['legend_model'])
        _h_sig.append(_ln_mod)
    ax_c.set_xlim(0, 2)
    ax_c.invert_yaxis()
    ax_c.set_xlabel(T['x_phase'])
    ax_c.set_ylabel(T['y_phase'])
    ax_c.set_title(T['p_fold1'].format(p=P), loc='left')

    #   「20 箱中位 + 3 阶谐波拟合」一个。
    #   合成一个时 E1/E2/E3 与红中位线排在同一行，红实线会被读成"又一个 epoch"、
    #   E1 会被读成"那条线"（上一版就出过把红线标成 E1 的误读）。
    #   两个 legend() 不能共存，先画的那个要用 add_artist 挂住，否则被后者顶掉。
    lg_ep = ax_c.legend(handles=_h_ep, loc='upper right', ncol=3,
                        handletextpad=0.2, columnspacing=0.9,
                        title=T['legend_ep'], title_fontsize=8.0,
                        frameon=True, framealpha=0.85, edgecolor='none')
    ax_c.add_artist(lg_ep)
    lg = ax_c.legend(handles=_h_sig, loc='lower right', ncol=2, handletextpad=0.2,
                     columnspacing=0.9,
                     title=T['legend_ratio'].format(r=harm[1] / harm[0]),
                     title_fontsize=8.5, frameon=True, framealpha=0.85,
                     edgecolor='none')
    lg.get_title().set_color(MED_COL)
    amp1 = float(np.nanmax(ys) - np.nanmin(ys)) if len(ys) else float('nan')

    # (d) 2P：灰点 + 中位（与 (c) 刻意不同，避免"两张一样的图"）
    # 2P 相位同样跟着平移：一个 2P 圈 = 2 个 P 圈，所以 P 相位偏移 _ph_off
    # 在 2P 相位单位里是 _ph_off / 2。不跟着移，(d) 的极值就会跑到 x=0.125 去。
    ph_d = (((mjd - mjd.min()) * 1440.0 / (2.0 * P)) % 1.0 - _ph_off / 2.0) % 1.0
    ph2d = np.concatenate([ph_d, ph_d + 1.0])
    m2d = np.concatenate([mag, mag])
    ax_d.plot(ph2d, m2d, '.', ms=2.0, color='#9a9a9a', alpha=0.45)
    xd, yd, ed, nd = _binmedian_err(ph2d, m2d)
    ax_d.fill_between(xd, yd - ed, yd + ed, color=MED_COL, alpha=0.22, lw=0, zorder=2)
    ax_d.plot(xd, yd, '-', color=MED_COL, lw=1.7, zorder=3)
    if show_model:
        # (d) 的横轴是 2P 相位，模型周期是 P：相位要乘 2 再取模，
        # 否则模型线会在 4 个 P 周期上只重复 2 次，和散点对不上。
        _pgd = np.linspace(0.0, 2.0, 481)
        ax_d.plot(_pgd, _harm_model((2.0 * _pgd) % 1.0), '-', color=DARK, lw=1.05,
                  alpha=0.9, zorder=4)
    ax_d.set_xlim(0, 2)
    ax_d.invert_yaxis()
    ax_d.set_xlabel(T['x_phase'])
    ax_d.set_ylabel(T['y_phase'])
    ax_d.set_title(T['p_fold2'].format(p=2 * P), loc='left')

    # 折叠面板纵轴：默认沿用全量程（离群点也看得见）；fold_zoom 收到 1–99 百分位，
    # 让 0.1–0.2 mag 的波形（含刚加的模型线）真的可读。

    if fold_zoom:
        _lo, _hi = (float(v) for v in np.nanpercentile(mag, [1, 99]))
        _pad = 0.15 * max(_hi - _lo, 1e-3)
        for _ax in (ax_c, ax_d):
            _ax.set_ylim(_hi + _pad, _lo - _pad)

    # (e) 周期图
    ax_e.plot(f_cd, pw, '-', color=DARK, lw=0.7)
    # 窗口以主峰为中心；贴边时（P 靠近段边界）向另一侧补足，避免峰被切在轴外
    span = 6.0
    lo, hi = max(f_cd.min(), f0 - span), min(f_cd.max(), f0 + span)
    if hi - lo < 1.6 * span:
        if lo <= f_cd.min() + 1e-9:
            hi = min(f_cd.max(), lo + 1.6 * span)
        else:
            lo = max(f_cd.min(), hi - 1.6 * span)
    ax_e.set_xlim(lo, hi)
    ax_e.axvline(f0, color=MED_COL, lw=1.1, ls='--')
    ax_e.set_xlabel(T['x_freq'])
    ax_e.set_ylabel(T['y_pow'])
    _tag = T['p_gls_w'] if emag_use is not None else T['p_gls_now']
    ax_e.set_title(_tag, loc='left')
    from scipy.signal import find_peaks
    pk, _ = find_peaks(pw, distance=max(3, nf // 200))

    #   旧版只写一个数，看图的人（包括我自己）会以为程序挑错了峰。
    if len(pk):
        i_top = max(pk, key=lambda i: pw[i])
        _P_top = 1440.0 / f_cd[i_top]
        _same = abs(_P_top - P) / P < 5e-4
        ax_e.text(0.985, 0.94, T['peak_top'].format(p=_P_top), ha='right', va='top',
                  transform=ax_e.transAxes, fontsize=8.0, color=DARK,
                  bbox=dict(fc='white', ec='none', alpha=0.75, pad=1.2))
        if not _same:
            ax_e.axvline(f_cd[i_top], color='#7B3294', lw=1.0, ls=':')
            ax_e.text(0.985, 0.855, T['peak_diff'], ha='right', va='top',
                      transform=ax_e.transAxes, fontsize=7.6, color='#7B3294',
                      bbox=dict(fc='white', ec='none', alpha=0.75, pad=1.0))
    ins = ax_e.inset_axes([0.06, 0.56, 0.36, 0.40])
    near = (f_cd > f0 - 1.6) & (f_cd < f0 + 1.6)
    ins.plot(f_cd[near], pw[near], '-', color=DARK, lw=0.7)
    ins.axvline(f0, color=MED_COL, lw=1.0, ls='--')
    for k in (-1.0027, 1.0027):
        ins.axvline(f0 + k, color='#888888', lw=0.9, ls=':')
    ins.set_xticks(np.round([f0 - 1.0, f0, f0 + 1.0], 2))
    ins.tick_params(labelsize=7)
    ins.set_title(T['zoom'], fontsize=8, pad=2)
    ins.set_xlabel(T['x_freq'], fontsize=7.5, labelpad=1)

    # (f) PS1
    ax_f.set_xticks([])
    ax_f.set_yticks([])
    ax_f.set_title(T['p_ps1'], loc='left')
    if ps1_png:
        img = plt.imread(ps1_png)
        ax_f.imshow(img, interpolation='lanczos')
        h, w = img.shape[:2]
        ax_f.add_patch(Circle((w / 2, h / 2), radius=2.0 / (ps1_fov / w),
                              fill=False, ec='#E4002B', lw=1.6))
        ax_f.text(0.02, -0.07, T['ps1_note'], transform=ax_f.transAxes, fontsize=8,
                  color='#333333')
    else:
        ax_f.text(0.5, 0.5, 'PS1 unavailable', ha='center', va='center',
                  transform=ax_f.transAxes, color='#888888')

    fig.suptitle(T['sup'].format(name=jname(ra, dec), zmag=zmag, p=P, e=P_err,
                                 amp=amp1, n=len(mjd)),
                 fontsize=14, y=0.972)
    if coh is not None and np.isfinite(coh):
        fig.text(0.5, 0.932, T['sub'].format(nep=nep, base=base, coh=coh),
                 ha='center', fontsize=10, color='#333333')
    else:
        # 相干度算不出来（同一 epoch 内点数不足）：只报 epoch 数与基线，不编数字
        sub = T['sub'].format(nep=nep, base=base, coh=float('nan'))
        parts = [p for p in sub.split('·') if 'phase coherence' not in p.lower()
                 and '相干度' not in p]
        fig.text(0.5, 0.932, '   ·   '.join(p.strip() for p in parts),
                 ha='center', fontsize=10, color='#333333')

    fig.savefig(out_png, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return out_png, dict(amp_20bin=amp1, A1=harm[0], A2=harm[1], A3=harm[2],
                         a2_a1=harm[1] / harm[0], n_epoch=nep, baseline_d=base,
                         n_panel_max_peak=float(np.nanmax(pw)))
