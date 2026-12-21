# -*- coding: utf-8 -*-
"""光变去势（detrend）与 epoch/夜零点改正（）。

为什么要单独一个模块
--------------------
  · 夜与夜的中位星等差只有 **0.002–0.006 mag**（亮星 16–18 等），
    比单点误差大不了多少 ⇒ 现有 S/M/L 段（5–1440 min）搜索**不需要**去势。
  · 真正需要去势的是两类：
      1. 残差事件搜索（减掉周期模型后找耀发/掩星）——长趋势会把基线抬走；
      2. 长周期/多周期目标（P 与基线可比）——趋势会吃掉或伪造低频峰。

做法与风险
----------
  · `epoch_offsets`：按 >30 d 空档切 3 个 epoch，各减一个加权均值。
    最安全，只去掉 3 个常数，不会碰到任何周期信号。
  · `smooth_trend`：按 `knot_days` 分箱取加权均值再线性插值。
    **knot_days 必须 ≥ 2×目标周期**，否则会把真信号当趋势减掉
    （P=5.7 h、knot=1 d 时已经开始压振幅）。
  · 两种方法都返回趋势本身，便于检查“减掉的到底是系统还是物理”。

用法
----
    from dreams import detrend as D
    trend, y_det = D.detrend(t, mag, emag, method='spline', P_min=47.9)
    # y_det 是扣掉趋势后的星等（坏点保留原值，不静默改成 0）

单位：t 秒、P_min 分钟、星等 mag。
"""
from __future__ import annotations

import numpy as np


def _wmean(y, w):
    s = w.sum()
    return float((w * y).sum() / s) if s > 0 else float("nan")


def epoch_offsets(t, mag, emag, gap_days=30.0):
    """按大空档切 epoch，各减加权均值。返回 (trend, y_det, n_epoch)。"""
    t = np.asarray(t, float)
    mag = np.asarray(mag, float)
    emag = np.asarray(emag, float)
    ok = np.isfinite(mag) & np.isfinite(emag) & (emag > 0)
    w = np.zeros_like(mag)
    w[ok] = 1.0 / emag[ok] ** 2
    ep = np.concatenate([[0], np.cumsum(np.diff(t) / 86400.0 > gap_days)])
    trend = np.zeros_like(mag)
    for k in np.unique(ep):
        s = (ep == k) & ok
        if s.any():
            trend[s] = _wmean(mag[s], w[s])
    y = np.where(ok, mag - trend, mag)
    return trend, y, int(ep.max()) + 1


def smooth_trend(t, mag, emag, knot_days=1.0, min_per_bin=3):
    """按 knot_days 分箱的加权均值趋势（空箱线性插值）。

    ★ knot_days 必须 ≥ 2×目标周期；否则会把真周期信号一起减掉。
    """
    t = np.asarray(t, float)
    mag = np.asarray(mag, float)
    emag = np.asarray(emag, float)
    ok = np.isfinite(mag) & np.isfinite(emag) & (emag > 0)
    w = np.zeros_like(mag)
    w[ok] = 1.0 / emag[ok] ** 2
    t0 = float(t.min())
    step = float(knot_days) * 86400.0
    nb = int(np.floor((t.max() - t0) / step)) + 1
    idx = np.clip(((t - t0) / step).astype(int), 0, nb - 1)
    xb = np.full(nb, np.nan)
    yb = np.full(nb, np.nan)
    for i in range(nb):
        s = (idx == i) & ok
        if int(s.sum()) >= int(min_per_bin):
            xb[i] = float(t[s].mean())
            yb[i] = _wmean(mag[s], w[s])
    good = np.isfinite(yb)
    if good.sum() < 2:
        raise ValueError("趋势箱不足（数据太稀或 knot_days 太小）")
    trend = np.interp(t, xb[good], yb[good])
    y = np.where(ok, mag - trend, mag)
    return trend, y, int(good.sum())


def detrend(t, mag, emag, method="epoch", P_min=None, knot_days=None,
            gap_days=30.0):
    """统一入口。返回 dict(trend, mag, removed_rms, method, knot_days)。

    method:
      'epoch'  — 每 epoch 一个常数（默认，最安全）
      'spline' — 平滑趋势；knot_days 缺省时取 max(2×P, 0.5 d)
      'none'   — 不动
    """
    t = np.asarray(t, float)
    mag = np.asarray(mag, float)
    emag = np.asarray(emag, float)
    ok = np.isfinite(mag) & np.isfinite(emag) & (emag > 0)
    if method == "none":
        return dict(trend=np.zeros_like(mag), mag=mag.copy(),
                    removed_rms=0.0, method="none", knot_days=None)
    if method == "epoch":
        trend, y, nep = epoch_offsets(t, mag, emag, gap_days=gap_days)
        return dict(trend=trend, mag=y, removed_rms=0.0,
                    method=f"epoch({nep})", knot_days=None)
    if method == "spline":
        if knot_days is None:
            if P_min:
                knot_days = max(2.0 * float(P_min) / 1440.0, 0.5)
            else:
                knot_days = 1.0
        trend, y, nb = smooth_trend(t, mag, emag, knot_days=knot_days)
        w = np.zeros_like(mag)
        w[ok] = 1.0 / emag[ok] ** 2
        mean_t = _wmean(trend[ok], w[ok])
        removed = float(np.sqrt(_wmean((trend[ok] - mean_t) ** 2, w[ok])))
        return dict(trend=trend, mag=y, removed_rms=removed,
                    method=f"spline({nb} bins)", knot_days=float(knot_days))
    raise ValueError(f"未知 method: {method}")
