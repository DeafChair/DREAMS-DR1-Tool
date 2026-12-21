# -*- coding: utf-8 -*-
"""食变星 O-C（观测减计算）测量（）。

做什么
------
给一个周期 P（分钟），逐夜量一个相位偏移 δ，和线性历表比，得到 O-C 表；
再拟合 O-C = a + b·t + c·t²，回答两件事：
  · 周期准不准（b → ΔP）
  · 周期有没有在变（c → dP/dt）

为什么用“整夜相位偏移”而不是“逐食甚抛物线”
--------------------------------------------
  · 逐食甚抛物线对窗口极敏感。一晚只有 ~20 点靠近食甚时，二次项会被
    食外平底和采样空隙拉飞（实测把 ±41 min 窗口的谷底从 +2 min 拉到 -52 min），
    10 个食甚里 0 个通过。
  · 整夜相位偏移用**整夜所有点**对一个全局模板做相关，等价于把一晚当一次
    测量；注入检验（dP/dt=1e-7）误差 15–25 s，O-C 走势与注入一致。
所以默认走整夜偏移；逐食甚抛物线只作为 `minima` 诊断保留，不参与判据。

硬口径
------
  · 时间一律用 `Block._t()`（默认 light_travel=True，含光行时改正）。
    用未改正 mjd 对 P<1 h 目标会造出“周期在变”（4304 那次的 719 s）。
  · 周期细化只在 ±0.5% 内做（库里的周期本来就是同一套 LS 网格的峰；
    给 ±2% 会放进 1 d 边带假峰，实测把 344 min 拉到 348 min）。
  · 混源会让食甚位移；用之前先过 `dreams/blend.py`。
  · 三 epoch 只有 3 簇点：线性项可靠，二次项只能当“有没有变化”的粗判，
    不能拿来宣布第三体轨道。

用法
----
    from dreams import oc
    res = oc.solve(t, mag, emag, P_min=344.3)
    print(res["P_min"], res["ephemeris"]["dPdt"])
    oc.selftest(t, emag, P_min=344.3, dPdt=1e-7)

单位约定
--------
  · 输入/输出 t 都是秒（含光行时改正）
  · P_min 分钟；内部 P 秒
  · O-C、误差：秒；t_day：天（相对第一个夜晚）
"""
from __future__ import annotations

import numpy as np

TEMPLATE_BINS = 200
SHIFT_GRID = 1001          # ±0.25 周期，步长 5e-4 周期
NIGHT_GAP_DAYS = 0.4       # 超过它就是另一夜（与 epoch.py 的短周期切法一致）
MIN_NIGHT_PTS = 20


def _mask(mag, emag):
    mag = np.asarray(mag, float)
    emag = np.asarray(emag, float)
    return np.isfinite(mag) & np.isfinite(emag) & (emag > 0) & (emag < 0.5)


def _nights(t):
    t = np.asarray(t, float)
    return np.concatenate([[0], np.cumsum(np.diff(t) / 86400.0 > NIGHT_GAP_DAYS)])


def build_template(t, mag, w, P, nb=TEMPLATE_BINS):
    """按相位铺 200 箱的加权平均模板（循环插值 + 3 箱平滑）。"""
    ph = (np.asarray(t, float) / P) % 1.0
    idx = np.minimum((ph * nb).astype(int), nb - 1)
    T = np.full(nb, np.nan)
    for i in range(nb):
        s = idx == i
        if s.any():
            T[i] = float((w[s] * mag[s]).sum() / w[s].sum())
    good = np.isfinite(T)
    if good.sum() < nb * 0.8:
        return None
    xs = np.arange(nb)
    T = np.interp(xs, xs[good], T[good], period=nb)
    k = np.array([1.0, 2.0, 1.0])
    k /= k.sum()
    T = np.convolve(np.r_[T[-1], T, T[0]], k, mode="same")[1:-1]
    return T


def _tmpl(T, ph):
    nb = len(T)
    x = (np.asarray(ph, float) % 1.0) * nb
    i0 = np.floor(x).astype(int) % nb
    i1 = (i0 + 1) % nb
    f = x - np.floor(x)
    return T[i0] * (1.0 - f) + T[i1] * f


def night_shifts(t, mag, emag, P, T, min_pts=MIN_NIGHT_PTS):
    """逐夜量相位偏移。返回 list[dict(night, n, tmid, delta, err, depth)]。"""
    t = np.asarray(t, float)
    mag = np.asarray(mag, float)
    emag = np.asarray(emag, float)
    w = 1.0 / emag ** 2
    night = _nights(t)
    grid = np.linspace(-0.25, 0.25, SHIFT_GRID)
    dg = grid[1] - grid[0]
    rows = []
    for nid in np.unique(night):
        s = night == nid
        if int(s.sum()) < int(min_pts):
            continue
        tt, yy, ww = t[s], mag[s], w[s]
        base = (tt / P) % 1.0
        chi = np.empty(len(grid))
        for j, d in enumerate(grid):
            m = _tmpl(T, base + d)
            off = float((ww * (yy - m)).sum() / ww.sum())
            chi[j] = float((ww * (yy - m - off) ** 2).sum())
        j = int(np.argmin(chi))
        if 0 < j < len(grid) - 1:
            c0, c1, c2 = chi[j - 1], chi[j], chi[j + 1]
            den = c0 - 2.0 * c1 + c2
            d = grid[j] + (0.5 * (c0 - c2) / den * dg if abs(den) > 1e-30 else 0.0)
            curv = den / dg ** 2
            err = float(np.sqrt(2.0 / curv)) if curv > 0 else float("nan")
        else:
            d, err = grid[j], float("nan")
        # 这一夜模板覆盖的振幅：太小的夜（没覆盖食）偏移不可信
        m = _tmpl(T, base + d)
        depth = float(np.ptp(m))
        rows.append(dict(night=int(nid), n=int(s.sum()), tmid=float(tt.mean()),
                         delta=float(d), err=err, depth=depth))
    return rows


def refine_period(t, mag, emag, P_min, frac=0.005, oversample=20.0):
    """在 P_min 的 ±frac 内用 LS 细扫频率，返回 (P_ref_min, power)。

    ★ frac 默认只给 0.5%：库里的周期本来就是这个 LS 网格上的峰，
      真实周期与它的差不会超过 1/T 对应的 ΔP/P = P/T（P=5.7h、T=110d 时约 0.2%）。
      给 2% 会放进 1 d 边带上的假峰（实测把 344 min 拉到 348 min）。
    """
    from . import prewhiten as PW

    ok = _mask(mag, emag)
    t, mag, emag = np.asarray(t, float)[ok], np.asarray(mag, float)[ok], np.asarray(emag, float)[ok]
    y, w, _ = PW._prepare(mag, emag)
    f0 = 1.0 / (float(P_min) * 60.0)
    freqs, power, _df = PW.ls_spectrum(t, y, w, f0 * (1 - frac), f0 * (1 + frac),
                                       oversample=oversample)
    i = int(np.argmax(power))
    fpk, ppk = PW.peak_refine(freqs, power, i)
    return float(1.0 / fpk / 60.0), float(ppk)


def fit_ephemeris(rows, P, order=2, t_ref=None):
    """O-C = a + b·t + c·t²（t 秒，相对 t_ref）。

    返回 dict(coef, err, dP_s, dP_s_err, dPdt, dPdt_err, significance,
              chi2, dof, rms_s, n)
    · dP_s = -b·P（秒：线性项对应的周期修正）
    · dPdt = 2·c·P（无量纲 d/d）
    """
    if len(rows) < (order + 2):
        return None
    tt = np.array([r["tmid"] for r in rows], float)
    oc = np.array([r["delta"] * P for r in rows], float)
    err = np.array([r["err"] * P for r in rows], float)
    ok = np.isfinite(err) & (err > 0) & (err < P / 8.0)
    if ok.sum() < (order + 2):
        return None
    tt, oc, err = tt[ok], oc[ok], err[ok]
    if t_ref is None:
        t_ref = float(np.average(tt, weights=1.0 / err ** 2))
    x = (tt - t_ref)
    cols = [np.ones_like(x), x]
    if order >= 2:
        cols.append(x * x)
    A = np.column_stack(cols)
    w = 1.0 / err ** 2
    Aw = A * np.sqrt(w)[:, None]
    coef, *_ = np.linalg.lstsq(Aw, oc * np.sqrt(w), rcond=None)
    resid = oc - A @ coef
    chi2 = float((w * resid ** 2).sum())
    dof = max(len(x) - A.shape[1], 1)
    try:
        cov = np.linalg.inv(Aw.T @ Aw) * (chi2 / dof)
        perr = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        perr = np.full(len(coef), np.nan)
    out = dict(coef=coef.tolist(), err=perr.tolist(), t_ref=float(t_ref),
               dP_s=float(-coef[1] * P),
               dP_s_err=float(perr[1] * P),
               chi2=chi2, dof=dof, n=int(len(x)),
               rms_s=float(np.sqrt((w * resid ** 2).sum() / w.sum())))
    if order >= 2 and len(coef) > 2:
        c, ce = float(coef[2]), float(perr[2])
        out.update(c_s=c, c_s_err=ce,
                   dPdt=float(2.0 * c * P),
                   dPdt_err=float(2.0 * ce * P),
                   significance=float(abs(c) / ce) if ce > 0 else float("inf"))
    return out


def _phase_min_rms(t, mag, P, nb=200):
    """只做诊断：折叠后最深箱的位置与深度。"""
    ph = (np.asarray(t, float) / P) % 1.0
    idx = np.minimum((ph * nb).astype(int), nb - 1)
    med = np.full(nb, np.nan)
    for i in range(nb):
        s = idx == i
        if s.any():
            med[i] = np.median(mag[s])
    if not np.isfinite(med).any():
        return float("nan"), float("nan")
    k = int(np.nanargmin(med))
    return float((k + 0.5) / nb), float(np.nanmedian(med) - med[k])


def solve(t, mag, emag, P_min, refine=True, n_iter=4, order=2,
          min_pts=MIN_NIGHT_PTS):
    """完整流程：细化 P → 建模板 → 逐夜偏移 → 拟合历表 → 再修 P。

    返回 dict(P_min, P0_min, ph_min, depth, shifts, ephemeris,
              template, n_points, coherence)
    """
    t = np.asarray(t, float)
    ok = _mask(mag, emag)
    if ok.sum() < 60:
        raise ValueError(f"有效点太少（{int(ok.sum())}）")
    tt, mm, ee = t[ok], np.asarray(mag, float)[ok], np.asarray(emag, float)[ok]
    P0_min = float(P_min)
    P = P0_min * 60.0
    if refine:
        P = refine_period(tt, mm, ee, P0_min)[0] * 60.0
    T = None
    rows = []
    for _ in range(int(n_iter)):
        T = build_template(tt, mm, 1.0 / ee ** 2, P)
        if T is None:
            break
        rows = night_shifts(tt, mm, ee, P, T, min_pts=min_pts)
        ep = fit_ephemeris(rows, P, order=1)
        if ep is None:
            break
        dP = ep["dP_s"]
        if not np.isfinite(dP) or abs(dP) > 0.01 * P:
            break
        P = P + dP
    T = build_template(tt, mm, 1.0 / ee ** 2, P)
    rows = night_shifts(tt, mm, ee, P, T, min_pts=min_pts)
    ep = fit_ephemeris(rows, P, order=order)
    ph_min, depth = _phase_min_rms(tt, mm, P)
    # 相干度必须用**放大前**的形式误差算，否则 χ² 被自己归一成 1，等于没测
    coh = float("nan")
    if ep and len(rows) >= 3:
        oc = np.array([r["delta"] * P for r in rows])
        er = np.array([r["err"] * P for r in rows])
        good = np.isfinite(er) & (er > 0)
        if good.sum() >= 3:
            mean = np.average(oc[good], weights=1.0 / er[good] ** 2)
            chi_c = float((((oc[good] - mean) / er[good]) ** 2).sum())
            coh = chi_c / max(good.sum() - 1, 1)   # reduced chi²，≈1 才自洽
    # 若逐夜散度远大于形式误差（χ²_red>>1），把逐夜误差放大到实际散度，
    # 否则表里会出现 “±1 s 但散开 150 s” 的假精度（实测 D02.N2.0502|2334）。
    if ep and ep.get("dof", 0) > 0 and ep["chi2"] > ep["dof"]:
        scale = float(np.sqrt(ep["chi2"] / ep["dof"]))
        for r in rows:
            if np.isfinite(r["err"]):
                r["err"] *= scale
        ep = fit_ephemeris(rows, P, order=order)
    return dict(P_min=float(P / 60.0), P0_min=P0_min, ph_min=ph_min, depth=depth,
                shifts=rows, ephemeris=ep, template=T, n_points=int(ok.sum()),
                coherence=coh)


def simulate(t, emag, P_min, depth=0.30, dPdt=0.0, lite_amp_s=0.0,
             lite_period_d=200.0, sigma_phase=0.02, sec_ratio=0.4,
             ellipsoidal=0.02, seed=1):
    """用真实采样时间造一条已知历表的食双星光变（注入检验用）。

    · dPdt 单位 d/d（无量纲），O-C ≈ 0.5·dPdt·t²/P0
    · lite_amp_s：光行时半振幅（秒）
    """
    rng = np.random.default_rng(seed)
    t = np.asarray(t, float)
    emag = np.asarray(emag, float)
    P0 = float(P_min) * 60.0
    T0 = t.min()
    dt = t - T0
    A = float(lite_amp_s)
    if A != 0.0:
        P3 = float(lite_period_d) * 86400.0
        t_rec = t - A * np.sin(2.0 * np.pi * dt / P3)
    else:
        t_rec = t
    dtr = t_rec - T0
    phi = dtr / P0 - 0.5 * float(dPdt) * dtr * dtr / (P0 * P0)
    ph = phi % 1.0
    d = np.minimum(ph, 1.0 - ph)

    def gauss(x, s):
        return np.exp(-0.5 * (x / s) ** 2)

    m = (float(ellipsoidal) * np.cos(4.0 * np.pi * ph)
         - float(depth) * gauss(d, sigma_phase)
         - float(depth) * float(sec_ratio) * gauss(np.abs(ph - 0.5), sigma_phase))
    return 20.0 + m + rng.normal(0.0, emag)


def selftest(t, emag, P_min, dPdt=1e-7, lite_amp_s=0.0, seed=1):
    """注入已知 dPdt（和/或光行时），跑一遍 solve，看能不能收回。

    返回 dict(P_true_min, P_fit_min, dPdt_true, dPdt_fit, dPdt_err,
             recovered(bool), n_nights, coherence)
    """
    t = np.asarray(t, float)
    emag = np.asarray(emag, float)
    mag = simulate(t, emag, P_min, dPdt=dPdt, lite_amp_s=lite_amp_s, seed=seed)
    ok = _mask(mag, emag)
    res = solve(t[ok], mag[ok], emag[ok], P_min, order=2)
    ep = res["ephemeris"]
    dfit = ep.get("dPdt") if ep else None
    derr = ep.get("dPdt_err") if ep else None
    okrec = bool(dfit is not None and derr is not None and derr > 0
                 and abs(dfit - dPdt) < max(3.0 * derr, 0.5 * abs(dPdt)))
    return dict(P_true_min=float(P_min), P_fit_min=res["P_min"],
                dPdt_true=float(dPdt), dPdt_fit=dfit, dPdt_err=derr,
                recovered=okrec, n_nights=len(res["shifts"]),
                coherence=res["coherence"], rms_s=(ep or {}).get("rms_s"))
