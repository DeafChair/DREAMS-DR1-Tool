# -*- coding: utf-8 -*-
"""PS1 finding chart（单目标定位图）：四波段 g/r/i/y 彩色合成 + 3 样东西。

## 为什么要单独一份，而不是复用 knowncat.ps1_cutout

`knowncat.ps1_cutout` 走的是 fitscut 的**三通道**接口：`red=y&green=i&blue=g`。
那是 PS1 官方彩图的默认配方（y 进红），但它**没法把 r 放进去**，也没法做
"y 混入红通道"这种自定义配方。所以这里改成：逐波段取 **FITS** 单波段 cutout，
在本地做通道合成与拉伸，波段配方与拉伸参数都写在 docstring 里，可复现。

## 波段配方（本文件的口径，改之前先问）

    B = g
    G = r
    R = (i + y) / 2        ← y 混入红通道，权重各半

三个通道各自先做背景扣除 + asinh 软压缩，再进 RGB。为什么不用线性：
PS1 stack 的动态范围跨 4–5 个量级，线性拉伸要么天空全黑、要么核心全白，
20″ 的小视场里目标通常只占十几个像素，线性下会被压成一块白斑。

    x = clip((data - median) / (p_autoscale - median), 0, inf)
    y = arcsinh(x / soft) / arcsinh(1 / soft)

`autoscale` 是分位数（默认 99.0），`soft` 是软压缩系数（默认 0.02，越小越"提亮暗部"）。
为什么不用 fitscut 那种 autoscale=98：20″ 框里既有 G=17.9 的亮星、又有 20 等暗源，
99.5 会把暗端压死（实测除邻星外整个场近乎全黑），98 又把背景噪声抬成灰。
三个通道各用**自己的**分位数，所以星等差不会被抹平到看不出颜色。

## 与 fig6 面板 (f) 的关系

fig6 的 (f) 贴的是 `ps1_colour.png`（fitscut 直出 80×80）。本模块出的是**大图**
（默认长边 1200 px），版式对齐：同样 20″ 视场、同样 2″ 红圈、加比例尺与编号。
PS1 stack 原生 0.25″/px，20″ = 80 px，所以大图是**插值放大**（Lanczos），
不会凭空多出分辨率；图脚注里写明原生采样，避免有人当成 0.017″/px 的图。

用法

    from dreams import ps1chart as PC
    m = PC.finding_chart('ps1_chart.png', 267.70146, -29.59214,
                         label='D02.S9.0104|3212', z=19.88)
"""
from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import numpy as np

UA = {'User-Agent': 'DREAMS-verify/1.0 (finding chart)'}
PS1_NAMES = 'https://ps1images.stsci.edu/cgi-bin/ps1filenames.py'
PS1_CUT = 'https://ps1images.stsci.edu/cgi-bin/fitscut.cgi'
NATIVE_AS_PX = 0.25          # PS1 stack 像素标度，角秒/像素


def _get(url, timeout=180):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA),
                               timeout=timeout) as r:
        return r.read()


def _band_files(ra, dec):
    """ps1filenames → {'g': path, ...}（只要 stack，不要 warp）。"""
    txt = _get(f'{PS1_NAMES}?ra={ra}&dec={dec}&filters=griy&type=stack').decode(
        'utf-8', 'replace')
    files = {}
    for ln in txt.splitlines()[1:]:
        f = ln.split()
        if len(f) >= 8 and f[6] == 'stack':
            files[f[4]] = f[7]
    return files


def _band_data(path, ra, dec, size):
    """单波段 FITS cutout → (data, wcs 头)。data 是二维 float。"""
    from astropy.io import fits
    b = _get(f'{PS1_CUT}?red={path}&x={ra}&y={dec}&size={size}&wcs=1&format=fits')
    with fits.open(io.BytesIO(b)) as h:
        d = np.array(h[0].data, dtype=float)
        hdr = h[0].header.copy()
    return np.squeeze(d), hdr


def _stretch(a, autoscale=99.5, soft=0.03):
    """背景扣除 + asinh 软压缩 → [0, 1]。NaN/无覆盖一律压到 0（不是 1）。"""
    good = np.isfinite(a)
    if not good.any():
        return np.zeros_like(a, dtype=float)
    med = float(np.median(a[good]))
    hi = float(np.percentile(a[good], autoscale))
    span = hi - med
    if not np.isfinite(span) or span <= 0:
        span = float(np.std(a[good])) or 1.0
    x = np.clip((a - med) / span, 0.0, None)
    y = np.arcsinh(x / soft) / np.arcsinh(1.0 / soft)
    y[~good] = 0.0
    return np.clip(y, 0.0, 1.0)


def composite(ra, dec, size_arcsec=20.0, autoscale=99.0, soft=0.02, gamma=0.85):
    """取四波段并合成。返回 (rgb[H,W,3] ∈ [0,1], meta)。

    meta 里带 wcs（用于把世界坐标画到像素上）与逐波段的线性统计 —— 后者的用途是
    "这张图到底是真彩色还是三团灰"能查，不靠目视。
    """
    size = int(round(size_arcsec / NATIVE_AS_PX))
    files = _band_files(ra, dec)
    need = {'g', 'r', 'i', 'y'}
    if not need <= set(files):
        return None, dict(status='ERR', note=f'ps1filenames 缺波段 {sorted(files)}')
    raw, wcs = {}, None
    for b in ('g', 'r', 'i', 'y'):
        d, hdr = _band_data(files[b], ra, dec, size)
        raw[b] = d
        if wcs is None:
            from astropy.wcs import WCS
            wcs = WCS(hdr)
    n = raw['g'].shape
    if any(raw[b].shape != n for b in raw):
        return None, dict(status='ERR',
                          note=f'波段形状不一致 {[raw[b].shape for b in raw]}')
    st = {b: _stretch(raw[b], autoscale, soft) for b in raw}
    rgb = np.dstack([0.5 * (st['i'] + st['y']), st['r'], st['g']])   # R, G, B
    rgb = np.clip(rgb, 0.0, 1.0) ** float(gamma)
    meta = dict(status='OK', files=files, size_px=size, wcs=wcs,
                raw_med={b: float(np.nanmedian(raw[b])) for b in raw})
    return rgb, meta


def finding_chart(out_png, ra, dec, label, z=None, size_arcsec=20.0,
                  long_px=1200, circle_arcsec=2.0, autoscale=99.0, soft=0.02,
                  gamma=0.85, dpi=300, note_extra=None, extra_marks=()):
    """出一张 finding chart。返回 dict(status, path, 若干统计)。

      正式出图走 `band_charts()`。这里保留是为了复现 11-14 之前已经发出去的那张

    版式（与核验脚本的 ps1_colour.png 对齐，只是放大并加标注）：
      · 视场 `size_arcsec` 见方，北在上、东在左（PS1 原生取向）；
      · 目标处红圈，**直径** `circle_arcsec`；
      · 左上角深色条：目标编号 + 坐标 + 星等；
      · 左下角比例尺 2″；右下角 N 指北。
    """
    rgb, m = composite(ra, dec, size_arcsec, autoscale, soft, gamma)
    if rgb is None:
        return dict(status='ERR', note=m.get('note', 'composite failed'))
    wcs = m['wcs']
    n = m['size_px']
    pix_as = abs(float(wcs.pixel_scale_matrix[1, 1])) * 3600.0
    fov_as = n * pix_as

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig = plt.figure(figsize=(long_px / dpi, long_px / dpi), dpi=dpi)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.imshow(rgb, origin='upper', interpolation='lanczos',
              extent=(-0.5, n - 0.5, n - 0.5, -0.5))
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

    # 目标像素（WCS 精确，不用图中心假设）
    x0, y0 = wcs.all_world2pix(np.array([[ra, dec]]), 0, ra_dec_order=True)[0]
    x0, y0 = float(x0), float(y0)
    rc = 0.5 * circle_arcsec / pix_as
    ax.add_patch(Circle((x0, y0), radius=rc, fill=False, ec='#FF2D2D', lw=2.2,
                        zorder=6))
    ax.text(x0, y0 + rc + 1.1, f'{circle_arcsec:g}$^{{\\prime\\prime}}$',
            color='#FF2D2D', fontsize=9.5, ha='center', va='top', zorder=7,
            bbox=dict(fc='black', ec='none', alpha=0.45, pad=1.6))

    # 邻近源：只画事实（谁、在哪、多亮），不替他物下"是不是同一颗"的判断
    for mk in extra_marks:
        xm, ym = wcs.all_world2pix(np.array([[mk['ra'], mk['dec']]]), 0,
                                   ra_dec_order=True)[0]
        xm, ym = float(xm), float(ym)
        ax.add_patch(Circle((xm, ym), radius=0.5 * mk.get('diam_as', 2.0) / pix_as,
                            fill=False, ec=mk.get('color', '#8CD3FF'), lw=1.5,
                            ls=mk.get('ls', '--'), zorder=6))
        ax.text(xm, ym - 1.1, mk.get('label', ''), color=mk.get('color', '#8CD3FF'),
                fontsize=8.6, ha='center', va='bottom', zorder=7,
                bbox=dict(fc='black', ec='none', alpha=0.45, pad=1.4))

    hh = int(ra / 15.0)
    mm = int((ra / 15.0 - hh) * 60)
    ss = (ra / 15.0 - hh - mm / 60) * 3600
    sgn = '+' if dec >= 0 else '-'
    dd = int(abs(dec))
    dm = int((abs(dec) - dd) * 60)
    ds = (abs(dec) - dd - dm / 60) * 3600
    coord = f'J2000  {hh:02d}h{mm:02d}m{ss:05.2f}s  {sgn}{dd:02d}d{dm:02d}m{ds:04.1f}s'
    line1 = 'DREAMS DR1   ' + label
    line2 = coord + (f'   z = {z:.2f}' if z is not None else '')
    ax.text(0.018, 0.982, line1, transform=ax.transAxes, color='white',
            fontsize=13.5, fontweight='bold', ha='left', va='top', zorder=7,
            bbox=dict(fc='black', ec='none', alpha=0.55, pad=4.0))
    ax.text(0.018, 0.940, line2, transform=ax.transAxes, color='#EDEDED',
            fontsize=10.0, ha='left', va='top', zorder=7,
            bbox=dict(fc='black', ec='none', alpha=0.55, pad=3.2))

    # 比例尺 2″（视场 20″ 时占 10%）
    bar = 2.0
    xb, yb = 0.05 * n, 0.945 * n
    ax.plot([xb, xb + bar / pix_as], [yb, yb], color='black', lw=4.2,
            solid_capstyle='butt', zorder=7)
    ax.plot([xb, xb + bar / pix_as], [yb, yb], color='white', lw=2.0,
            solid_capstyle='butt', zorder=8)
    ax.text(xb + 0.5 * bar / pix_as, yb + 0.6, f'{bar:g}$^{{\\prime\\prime}}$',
            color='white', fontsize=9.5, ha='center', va='top', zorder=8,
            bbox=dict(fc='black', ec='none', alpha=0.45, pad=1.4))

    # 指北（PS1 stack：北向上、东向左）
    ax.annotate('N', xy=(0.94 * n, 0.06 * n), xytext=(0.94 * n, 0.16 * n),
                color='white', fontsize=11, fontweight='bold', ha='center',
                va='center', zorder=8,
                arrowprops=dict(arrowstyle='-|>', color='white', lw=1.8,
                                shrinkA=2, shrinkB=2))

    foot = (f'PS1 3$\\pi$ stack $griy$    $g\\to B$, $r\\to G$, $i\\to R$, '
            f'$y\\to R/2$    field {fov_as:.1f}$^{{\\prime\\prime}}$    '
            f'native {pix_as:.2f}$^{{\\prime\\prime}}$/px')
    if note_extra:
        foot = note_extra + '    ' + foot
    ax.text(0.018, 0.014, foot, transform=ax.transAxes, color='#DDDDDD',
            fontsize=7.6, ha='left', va='bottom', zorder=7,
            bbox=dict(fc='black', ec='none', alpha=0.5, pad=2.6))

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, facecolor='black')
    plt.close(fig)

    out = dict(status='OK', path=str(out_png), files=m['files'],
               size_px=n, pix_as=pix_as, fov_as=fov_as, long_px=long_px,
               circle_as=circle_arcsec, autoscale=autoscale, soft=soft,
               gamma=gamma, ra=float(ra), dec=float(dec), z=z,
               rgb_p99=[float(np.percentile(rgb[..., i], 99)) for i in range(3)],
               rgb_mean=[float(rgb[..., i].mean()) for i in range(3)])
    return out


def target_photometry(ra, dec, size_arcsec=20.0, box_px=2):
    """顺手给一张"目标在四波段里到底有没有"的账（红圈内峰值 vs 天空背景）。

    不用于下结论，只用来证明这张图上的红圈不是画在空白处。
    """
    rgb, m = composite(ra, dec, size_arcsec)
    if rgb is None:
        return m
    n = m['size_px']
    g = rgb.mean(axis=2)
    c = n // 2
    k = max(1, int(box_px))
    core = g[c - k:c + k + 1, c - k:c + k + 1]
    sky = np.concatenate([g[:4].ravel(), g[-4:].ravel(),
                          g[:, :4].ravel(), g[:, -4:].ravel()])
    med = float(np.median(sky))
    sig = float(1.4826 * np.median(np.abs(sky - med))) or 1e-6
    return dict(status='OK', core_max=float(core.max()), sky_med=med,
                sky_sig=sig, snr=(float(core.max()) - med) / sig)


# ══════════════════════════════════════════════════════════════════
def _render_panel(out_png, v, x0, y0, n, pix_as, line1, line2,
                  long_px=1200, circle_arcsec=2.0, dpi=300, row_order='upper',
                  scalebar_arcsec=2.0, extra_marks=()):
    r"""版式本体（**唯一一份**）：反相灰阶 + 一个红圈 + 左下 2″ 比例尺 + 上方两行标题。

    PS1 与 DREAMS 两路数据都走这里。区别只有一个 `row_order`：
      · PS1 fitscut 输出的数组第 0 行在北 → 'upper'；
      · DREAMS h5 `reference/image` 第 0 行在南（FITS 序，CD2_1<0 表示 +x 朝南）

    v 已归一到 [0,1]；gray_r 下 0 = 白。
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    hf = int(0.135 * long_px)
    fig = plt.figure(figsize=(long_px / dpi, (long_px + hf) / dpi), dpi=dpi,
                     facecolor='white')
    ax = fig.add_axes([0.0, 0.0, 1.0, long_px / (long_px + hf)])
    if row_order == 'upper':
        ext = (-0.5, n - 0.5, n - 0.5, -0.5)
        ylim = (n - 0.5, -0.5)
    else:
        ext = (-0.5, n - 0.5, -0.5, n - 0.5)
        ylim = (-0.5, n - 0.5)
    ax.imshow(v, origin=row_order, interpolation='lanczos', cmap='gray_r',
              vmin=0.0, vmax=1.0, extent=ext)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(*ylim)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

    # 唯一红圈：目标，直径 circle_arcsec
    ax.add_patch(Circle((x0, y0), 0.5 * circle_arcsec / pix_as, fill=False,
                        ec='#FF2D2D', lw=2.4, zorder=6))


    # 不替人下"是不是同一颗"的判断。坐标是本图数组索引（像素），因为 DREAMS 这
    # 一路的 h5 里没有可直接当 cutout WCS 用的东西；换算在建图脚本里做并自检。
    for mk in extra_marks:
        mx, my = float(mk['x']), float(mk['y'])
        col = mk.get('color', '#00E5FF')
        # 十字标中心：圈一大就盖住星本身，中心点必须另有一笔
        ax.plot([mx], [my], marker='+', ms=float(mk.get('ms', 10)), mew=1.5,
                color=col, zorder=8, linestyle='none')
        ax.add_patch(Circle((mx, my), 0.5 * float(mk.get('diam_as', 2.0)) / pix_as,
                            fill=False, ec=col, lw=1.4, ls=mk.get('ls', '--'),
                            zorder=6))
        ax.text(mx + float(mk.get('dx_as', 0.0)) / pix_as,
                my + float(mk.get('dy_as', 0.0)) / pix_as,
                mk.get('label', ''), color=col, fontsize=8.2,
                ha=mk.get('ha', 'left'), va=mk.get('va', 'center'), zorder=9,
                bbox=dict(fc='black', ec='none', alpha=0.62, pad=1.3))

    # 比例尺（黑线 + 白描边，任何背景都看得见）。默认 2″；DREAMS 27″ 视场用 10″，

    bar = float(scalebar_arcsec)
    xb = 0.06 * n
    yb = (0.945 if row_order == 'upper' else 0.055) * n
    ax.plot([xb, xb + bar / pix_as], [yb, yb], color='black', lw=4.6,
            solid_capstyle='butt', zorder=7)
    ax.plot([xb, xb + bar / pix_as], [yb, yb], color='white', lw=2.0,
            solid_capstyle='butt', zorder=8)
    va = 'top' if row_order == 'upper' else 'bottom'
    ax.text(xb + 0.5 * bar / pix_as, yb + (0.8 if row_order == 'upper' else -0.8),
            f'{bar:g}$^{{\\prime\\prime}}$', color='black', fontsize=10.5,
            ha='center', va=va, zorder=9, fontweight='bold',
            bbox=dict(fc='white', ec='none', alpha=0.8, pad=1.2))

    # 标题字号自适应：长 label（D01.S28.0601|4304）配 7 位小数坐标会把首尾裁到
    # 画布外。按字数估不准，用 renderer 实测宽度迭代缩字号。
    width_px = long_px * 0.96

    def _place(y, txt, base, color):
        t = fig.text(0.5, y, txt, ha='center', va='top', fontsize=base,
                     color=color)
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        for _ in range(30):
            if t.get_window_extent(renderer=rend).width <= width_px:
                break
            t.set_fontsize(t.get_fontsize() * 0.95)
            fig.canvas.draw()
        return t

    _place(1 - 18 / (long_px + hf), line1, 15, '#111')
    _place(1 - 68 / (long_px + hf), line2, 10.0, '#444')

    fig.savefig(out_png, dpi=dpi, facecolor='white')
    plt.close(fig)
    return str(out_png)


def array_chart(out_png, data, x, y, pix_as, label, source,
                ra=None, dec=None, z=None, size_arcsec=20.0, long_px=1200,
                circle_arcsec=2.0, k_sigma=6.0, soft=2.0, v_bg=0.176, dpi=300,
                row_order='lower', mask=None, scalebar_arcsec=2.0, extra_marks=()):
    r"""**本地数组也能出一张和 PS1 版式完全相同的 finding chart。**

    这里不重写版式，直接调 `_render_panel` —— 换的只有数据源。

    data : 二维数组（count）；mask : 同形状 bool，True = 坏像素，画成白块
    x, y : 目标在**数组索引**上的位置（x = 列，y = 行）

    ★ 拉伸：`band_charts` 的线性 `[sky-σ, sky+kσ]` 在 DREAMS 这份数据上太狠 ——
      seeing 1.7″ 把亮星糊成大块，线性映射下核心一刀切饱和成死黑团，暗源又被
          y = arcsinh(((d-sky)/σ)/soft) / arcsinh(k/σ),  soft 默认 2
      背景 0 → 0；1σ → 0.26；6σ 才到 1。高光被压、暗端保持线性，星点周围
      有渐变，1σ 量级的目标（A 的 z=19.42 在 reference 里只有 0.7σ）才看得见。
      `soft=None` 可退回 band_charts 原来的线性口径。
    """
    data = np.asarray(data, float)
    n = data.shape[0]
    if size_arcsec is not None:
        half = int(round(0.5 * size_arcsec / pix_as))
        xc, yc = int(round(x)), int(round(y))
        # 目标靠边时不能只 max(0, xc-half)：那样切出来的窗口比 2*half 小，

        # （boolean index 102 vs 100）。这里把窗口整体往里挪，保证始终是正方形。
        n = min(2 * half, data.shape[0], data.shape[1])
        x0i = min(max(0, xc - half), data.shape[1] - n)
        y0i = min(max(0, yc - half), data.shape[0] - n)

        # 结果目标被挪离中心 3.6–7.6″（D 已中招，H/K/C 重跑也会中招）。
        # finding chart 的第一要求是"目标在正中"；白条是真实坏像素，照实画，
        # 不能再靠挪窗口把它挪走。窗口只在目标贴边时整体内移。
        data = data[y0i:y0i + n, x0i:x0i + n]
        x, y = x - x0i, y - y0i
        if mask is not None:
            mask = np.asarray(mask, bool)[y0i:y0i + n, x0i:x0i + n]
        if extra_marks:
            extra_marks = [dict(mk, x=float(mk['x']) - x0i, y=float(mk['y']) - y0i)
                           for mk in extra_marks]

    sky, sig = _sky_sigma(data)
    if soft is None:
        v = np.clip((data - (sky - sig)) / ((k_sigma + 1.0) * sig), 0.0, 1.0)
    else:
        v = np.arcsinh(((data - sky) / sig) / soft) / np.arcsinh(k_sigma / soft)
        v = np.clip(v, 0.0, 1.0)

        # 星核才是 0。linear 直接 clip 会把背景顶成 255 纯白，星和背景之间没有

        # 钉在 v_bg，高光走 asinh 压缩，两头都有着落。
        v = v_bg + (1.0 - v_bg) * v
    v[~np.isfinite(data)] = 0.0
    nm = 0
    if mask is not None:
        nm = int(mask.sum())
        v[mask] = 0.0                              # 坏像素 → 白块
    line1 = f'{label}    {source}    {n * pix_as:.0f}$^{{\\prime\\prime}}$ field'
    line2 = ''
    if ra is not None and dec is not None:
        line2 += f'J2000 {ra:.5f} {dec:+.5f}'
    if z is not None:
        line2 += (('    ' if line2 else '') + f'z_DREAMS = {z:.2f}')
    line2 += (('    ' if line2 else '')
              + f'stretch {sky - sig:.3g}–{sky + k_sigma * sig:.3g}')
    p = _render_panel(out_png, v, x, y, n, pix_as, line1, line2,
                      long_px=long_px, circle_arcsec=circle_arcsec, dpi=dpi,
                      row_order=row_order, scalebar_arcsec=scalebar_arcsec,
                      extra_marks=extra_marks)
    yy, xx = np.mgrid[0:n, 0:n]
    r_px = np.hypot(xx - x, yy - y)
    core = v[(r_px * pix_as) <= 0.5 * circle_arcsec]
    ap3 = v[r_px <= 3.0]
    # 用均值/峰值而不是中位：圈内大半是背景（v=0），中位必然被拉成 0，

    return dict(status='OK', path=p, pix_as=pix_as, fov_as=n * pix_as,
                sky=sky, sigma=sig, masked_px=nm,
                disp_core=float(np.mean(core)) if core.size else 0.0,
                disp_core3=float(np.max(ap3)) if ap3.size else 0.0)


def band_charts(outdir, ra, dec, label, z=None, size_arcsec=20.0,
                long_px=1200, circle_arcsec=2.0, k_sigma=6.0,
                bands='griy', dpi=300, fmt='ps1_gray_{b}.png'):
    r"""**每波段一张灰度图**（ ：不要合成伪彩色，分开送）。

    为什么分开发：四波段合成就把"哪个波段里到底有没有"这件事糊成了一种颜色。
    回答不了；单波段灰度图能，而且能顺便看出两秒外那颗亮星在各波段的比例。

      · 只有一个红圈，不画十字、箭头、target 文字；
      · 反相灰阶 `gray_r`（黑星白底，期刊/VSX 的 finding chart 习惯）；
      · 上方标题：目标编号 + 波段 + 视场 + 坐标/星等；左下 2″ 比例尺。

    ★ 拉伸为什么按 σ 而不是按分位数：按 p99.5 归一，亮星一进画面就把暗端压死
      （实测本目标 i 波段红圈内的源只有 1σ/px 量级，p99.5 归一下来是一条 0 灰）。
      这里改成 `[sky-1σ, sky+kσ]` 线性映射（k 默认 6），噪声会显形 —— 这是故意的：
      一张把噪声也画出来的图，才不会被当成"圈里什么都没有"或"圈里有个源"的证据。
      噪声 σ 用相邻像元差的中位数估计（1.4826·MAD(Δ)/√2），对亮星晕的大尺度
      梯度免疫；用环带 MAD 会把晕当成噪声，σ 虚高 3 倍。
    """
    size = int(round(size_arcsec / NATIVE_AS_PX))
    files = _band_files(ra, dec)
    need = set(bands)
    if not need <= set(files):
        return dict(status='ERR', note=f'ps1filenames 缺波段 {sorted(set(files))}')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from astropy.wcs import WCS
    from matplotlib.patches import Circle

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    charts = []
    for b in bands:
        d, hdr = _band_data(files[b], ra, dec, size)
        wcs = WCS(hdr)
        n = d.shape[0]
        pix_as = abs(float(wcs.pixel_scale_matrix[1, 1])) * 3600.0
        x0, y0 = wcs.all_world2pix(np.array([[ra, dec]]), 0, ra_dec_order=True)[0]
        x0, y0 = float(x0), float(y0)
        sky, sig = _sky_sigma(d)

        v = np.clip((d - (sky - sig)) / ((k_sigma + 1.0) * sig), 0.0, 1.0)
        v[~np.isfinite(d)] = 0.0

        hf = int(0.135 * long_px)                 # 标题占的像素高度
        line1 = f'{label}    PS1 {b}    {n * pix_as:.0f}$^{{\\prime\\prime}}$ field'
        line2 = (f'J2000 {ra:.5f} {dec:+.5f}'
                 + (f'    z_DREAMS = {z:.2f}' if z is not None else '')
                 + f'    stretch {sky - sig:.3g}–{sky + k_sigma * sig:.3g}')
        p = outdir / fmt.format(b=b)
        _render_panel(p, v, x0, y0, n, pix_as, line1, line2,
                      long_px=long_px, circle_arcsec=circle_arcsec, dpi=dpi)

        yy, xx = np.mgrid[0:n, 0:n]
        r_as = np.hypot(xx - x0, yy - y0) * pix_as
        inap = r_as <= 0.5 * circle_arcsec
        charts.append(dict(band=b, path=str(p), pix_as=pix_as,
                           fov_as=n * pix_as, circle_as=circle_arcsec,
                           sky=sky, sigma=sig, long_px=long_px,
                           disp_core=float(np.median(v[inap])),
                           disp_sky=float(np.median(v[r_as > 4.0]))))
        print(f'   {b}: {p.name}  {long_px}x{long_px + hf} px  {n} px 原生 '
              f'{pix_as:.2f}″/px  σ={sig:.4g}  圈内灰阶 {charts[-1]["disp_core"]:.3f}')
    return dict(status='OK', charts=charts, size_px=size,
                files={b: files[b] for b in bands})


def _sky_sigma(d, pad=3):
    """天空中位 + 噪声 σ。σ 用相邻像元差的中位数：亮星晕是平滑梯度，差分后消失，
    环带 MAD 会把它算成"噪声"（实测同一幅图两种估法差 3 倍）。"""
    v = d[np.isfinite(d)]
    sky = float(np.median(v))
    dd = np.diff(d, axis=1)
    dd = dd[np.isfinite(dd)]
    if dd.size < 16:
        return sky, float(np.std(v)) or 1.0
    sig = 1.4826 * float(np.median(np.abs(dd - np.median(dd)))) / np.sqrt(2.0)
    if not np.isfinite(sig) or sig <= 0:
        sig = float(np.std(v)) or 1.0
    return sky, sig


def phot_table(ra, dec, size_arcsec=20.0, bands='griy', ap_radius_as=1.0,
               ctrl_around=None):
    """四波段孔径测光（`ap_radius_as` 是**半径**），外加**错位对照孔**。

    存在的意义：图上"看着有个暗源"必须能被数字复核，而且要看这个数字是不是
    邻居晕造成的。20″ 框里有颗 1.8″ 外的亮星，它的 PSF 翼在红圈位置仍有可观的
    通量 —— 所以除了目标孔，还在**绕那颗亮星转 90/180/270°** 的等距位置开同样
    大小的对照孔。目标孔与对照孔一个量级 ⇒ 不是独立源，是晕。

    sky/σ 用 `_sky_sigma`（相邻像元差估计），不用环带 MAD：后者把晕的梯度也算成
    噪声，本目标实测虚高 3 倍，会把 3σ 说成 1σ。
    """
    from astropy.wcs import WCS
    files = _band_files(ra, dec)
    out = {}
    for b in bands:
        d, hdr = _band_data(files[b], ra, dec, int(round(size_arcsec / NATIVE_AS_PX)))
        wcs = WCS(hdr)
        n = d.shape[0]
        pix_as = abs(float(wcs.pixel_scale_matrix[1, 1])) * 3600.0
        x0, y0 = wcs.all_world2pix(np.array([[ra, dec]]), 0, ra_dec_order=True)[0]
        x0, y0 = float(x0), float(y0)
        sky, sig = _sky_sigma(d)
        yy, xx = np.mgrid[0:n, 0:n]

        def _ap(px, py):
            m = ((xx - px) ** 2 + (yy - py) ** 2) <= (ap_radius_as / pix_as) ** 2
            v = d[m]
            v = v[np.isfinite(v)]
            fl = float(np.sum(v - sky))
            er = sig * np.sqrt(max(v.size, 1))
            return fl, er, fl / er if er > 0 else float('nan'), float(np.max(v))

        flux, err, snr, peak = _ap(x0, y0)
        row = dict(pix_as=pix_as, sky=sky, sigma=sig, flux=flux, err=err,
                   snr=snr, peak=peak, ctrl={})
        if ctrl_around is not None:
            xc, yc = wcs.all_world2pix(np.array([[ctrl_around[0], ctrl_around[1]]]),
                                       0, ra_dec_order=True)[0]
            dx, dy = x0 - float(xc), y0 - float(yc)
            for ang in (90, 180, 270):
                a = np.deg2rad(ang)
                px = float(xc) + dx * np.cos(a) - dy * np.sin(a)
                py = float(yc) + dx * np.sin(a) + dy * np.cos(a)
                if 0 <= px < n and 0 <= py < n:
                    f2, _, s2, _ = _ap(px, py)
                    row['ctrl'][f'{ang}deg'] = dict(flux=f2, snr=s2)
        out[b] = row
    return out
