# -*- coding: utf-8 -*-
"""单星 LS 频谱、逐频预白化与虚警率（）。

为什么要有这个模块
------------------
`dreams/period.py` 的 `ls_peaks` 只回答“最强峰在哪”，回答不了两件事：
  1. 减掉主峰之后，残差里还有没有第二周期（预白化）；
  2. 这个峰是真的还是噪声（虚警率 FAP）。
遇到多周期脉动、食双星 + 脉动、拍频就会漏。

口径（与 `period.py:ls_peaks` 完全一致，不许另立一套）
------------------------------------------------------
  · 频率单位 Hz；对外展示用分钟
  · y 先做加权均值扣除；w = 1/σ²
  · 归一化功率 P(f) = |Σ w y e^{-2πift}|² / (Σw · Σw y²)
  · 振幅 = 2|Σ w y e^{-iφ}| / Σw（正弦拟合，不是 p95-p5）
  · 虚警率用 Baluev/Scargle 解析式：
        p_single(z) = (1-z)^((N-3)/2)
        FAP(z) = 1 - (1 - p_single)^M,  M = (fmax-fmin)·T
    M 只是“独立频率数”的近似；最终以注入/置换检验为准（见 selftest）。

已知限制
--------
  · 采样窗（1 d 日混、62/40 d 空档边带）会造出假峰，预白化会把它“找”出来。
    任何第二周期在上报前必须做窗口函数检查和分 epoch 复核。
  · 预白化后的噪声不是白的（减掉的频率会带走自由度），FAP 只是近似。
  · 单带 z 没有颜色信息，不能凭振幅判物理类型。

用法
----
    from dreams import prewhiten as PW
    freqs, power, df = PW.ls_spectrum(t, y, w, fmin, fmax)
    peaks, resid = PW.prewhiten(t, mag, emag, fmin, fmax, n_iter=3)
"""
from __future__ import annotations

import numpy as np

CHUNK = 20000


def _prepare(mag, emag):
    mag = np.asarray(mag, dtype=np.float64)
    emag = np.asarray(emag, dtype=np.float64)
    ok = np.isfinite(mag) & np.isfinite(emag) & (emag > 0)
    w = np.zeros_like(mag)
    w[ok] = 1.0 / emag[ok] ** 2
    y = np.zeros_like(mag)
    if ok.any():
        y[ok] = mag[ok] - (w[ok] * mag[ok]).sum() / w[ok].sum()
    return y, w, ok


def ls_spectrum(t, y, w, fmin, fmax, oversample=5.0, chunk=CHUNK):
    """单星加权 LS 频谱。返回 (freqs_hz, power, df_hz)。

    `y` 必须是已扣加权均值的残差（`prewhiten` 内部会做）；
    功率归一化与 `period.py:ls_peaks` 逐字一致，可直接对照。
    """
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    T = float(t.max() - t.min())
    if not np.isfinite(T) or T <= 0:
        raise ValueError("基线为 0，无法做 LS")
    fmin = max(float(fmin), 1.0 / (T * 50.0))
    fmax = float(fmax)
    if fmax <= fmin:
        raise ValueError(f"频率范围非法: {fmin}..{fmax}")
    df = 1.0 / (T * float(oversample))
    nf = int(np.ceil((fmax - fmin) / df)) + 1
    freqs = fmin + np.arange(nf) * df
    wsum = w.sum()
    y2 = (w * y * y).sum()
    if wsum <= 0 or y2 <= 0:
        raise ValueError("权重/方差为 0，无法做 LS")
    p = np.empty(nf, dtype=np.float64)
    wy = w * y
    for s in range(0, nf, chunk):
        e = min(s + chunk, nf)
        arg = 2.0 * np.pi * freqs[s:e, None] * t[None, :]
        a = wy @ np.cos(arg).T
        b = wy @ (-np.sin(arg)).T
        p[s:e] = (a * a + b * b) / (wsum * y2)
    return freqs, p, df


def peak_refine(freqs, power, i):
    """三点抛物线细扫，返回 (f_ref, power_ref)。"""
    if 0 < i < len(power) - 1:
        y0, y1, y2 = power[i - 1], power[i], power[i + 1]
        den = y0 - 2.0 * y1 + y2
        off = 0.5 * (y0 - y2) / den if abs(den) > 1e-30 else 0.0
        df = freqs[1] - freqs[0]
        return float(freqs[i] + off * df), float(y1 - 0.25 * (y0 - y2) * off)
    return float(freqs[i]), float(power[i])


def fap(power, n_points, n_indep):
    """滑动的 Baluev/Scargle 虚警率（单频 p 值的最大值校正）。"""
    z = float(np.clip(power, 0.0, 1.0 - 1e-12))
    p_single = (1.0 - z) ** ((n_points - 3) / 2.0)
    return float(1.0 - (1.0 - p_single) ** max(float(n_indep), 1.0))


def fit_sinusoid(t, y, w, f):
    """加权最小二乘拟合一个正弦。返回 dict(amp, phase, model, amp_err)。"""
    t = np.asarray(t, float)
    arg = 2.0 * np.pi * float(f) * t
    A = np.column_stack([np.cos(arg), np.sin(arg), np.ones_like(t)])
    Aw = A * np.sqrt(w)[:, None]
    coef, *_ = np.linalg.lstsq(Aw, y * np.sqrt(w), rcond=None)
    model = A @ coef
    amp = float(np.hypot(coef[0], coef[1]))
    phase = float(np.arctan2(-coef[1], coef[0]))     # y = amp·cos(2πft + phase)
    dof = max(len(t) - 3, 1)
    resid = y - model
    s2 = float((w * resid ** 2).sum() / dof)
    try:
        cov = s2 * np.linalg.inv(Aw.T @ Aw)
        amp_err = float(np.sqrt(max(cov[0, 0] + cov[1, 1], 0.0)))
    except np.linalg.LinAlgError:
        amp_err = float("nan")
    return dict(amp=amp, amp_err=amp_err, phase=phase, model=model, coef=coef)


def prewhiten(t, mag, emag, fmin, fmax, n_iter=3, oversample=5.0,
              return_stages=False):
    """逐频预白化：找峰 → 拟合正弦 → 减掉 → 再找。

    返回 (peaks, resid)，peaks 每条:
      f_hz / P_min / power / amp_mmag / amp_err_mmag / fap / n / phase
    `resid` 是扣掉加权均值与所有已减正弦后的残差（与 mag 同长，坏点已掩为原值）。
    `return_stages=True` 时多返回 stages（每轮减峰**之前**的残差），
    供分 epoch 复核用：第 i 个峰要在 stages[i] 上查两段是否都在。
    """
    t = np.asarray(t, dtype=np.float64)
    y, w, ok = _prepare(mag, emag)
    resid = y.copy()
    active = ok & (w > 0)
    if active.sum() < 10:
        return ([], resid, []) if return_stages else ([], resid)
    T = float(t.max() - t.min())
    n_indep = max(1.0, (float(fmax) - float(fmin)) * T)
    peaks = []
    stages = []
    for _ in range(int(n_iter)):
        stages.append(resid.copy())
        freqs, power, _df = ls_spectrum(t[active], resid[active], w[active],
                                        fmin, fmax, oversample=oversample)
        i = int(np.argmax(power))
        fpk, ppk = peak_refine(freqs, power, i)
        fit = fit_sinusoid(t[active], resid[active], w[active], fpk)
        # 残差里再拟合，振幅才有意义（第一次等于主峰振幅）
        peaks.append(dict(
            f_hz=fpk, P_min=1.0 / fpk / 60.0, power=ppk,
            amp_mmag=fit["amp"] * 1000.0,
            amp_err_mmag=fit["amp_err"] * 1000.0,
            phase=fit["phase"],
            fap=fap(ppk, int(active.sum()), n_indep),
            n=int(active.sum()),
        ))
        resid[active] = resid[active] - fit["model"]
    if return_stages:
        return peaks, resid, stages
    return peaks, resid


def inject(t, mag, emag, P_min, amp_mmag, phase=0.0):
    """在真实光变上注入一个已知正弦，返回新的 mag（用于注入检验）。"""
    f = 1.0 / (float(P_min) * 60.0)
    return np.asarray(mag, float) + (amp_mmag / 1000.0) * np.cos(
        2.0 * np.pi * f * np.asarray(t, float) + float(phase))


def selftest(t, mag, emag, fmin, fmax, n_trials=20, amp_mmag=5.0, seed=0,
             tol=0.01):
    """注入-回收检验：随机 P2 注入已知振幅，看能不能在残差里找回来。

    返回 dict(detected, n_trials, rate, spurious, median_dp)。
    这是判断“预白化能不能用”的唯一硬证据；解析 FAP 只作参考。
    """
    rng = np.random.default_rng(seed)
    f_lo, f_hi = float(fmin), float(fmax)
    hit = 0
    spurious = 0
    dp = []
    for _ in range(int(n_trials)):
        # 在对数频率上均匀抽，避免偏袒短周期
        f2 = float(np.exp(rng.uniform(np.log(f_lo), np.log(f_hi))))
        P2 = 1.0 / f2 / 60.0
        ph = float(rng.uniform(0, 2 * np.pi))
        mg = inject(t, mag, emag, P2, amp_mmag, phase=ph)
        peaks, _ = prewhiten(t, mg, emag, fmin, fmax, n_iter=2)
        if not peaks:
            continue
        # 第一个是主信号（或注入），在全部峰里找与 P2 最近的
        best = min(peaks, key=lambda p: abs(np.log(p["P_min"] / P2)))
        rel = abs(best["P_min"] - P2) / P2
        if rel < tol and best["amp_mmag"] > 0.4 * amp_mmag:
            hit += 1
            dp.append(rel)
        else:
            spurious += 1
    return dict(n_trials=int(n_trials), detected=hit,
                rate=hit / max(int(n_trials), 1),
                spurious=spurious,
                median_rel=float(np.median(dp)) if dp else None)
