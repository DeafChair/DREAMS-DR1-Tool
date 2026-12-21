# -*- coding: utf-8 -*-
"""采样窗口定标：判一条候选是不是坐在窗口函数峰上（ALIAS / NEAR / CLEAR）。

  · 「同一周期上有很多条候选」不能当伪影证据 —— δ Sct / 相接双星本身就聚在 60–75 min，
    再叠上 refine_peak 的 0.005 μHz 格点，"逐位相同"在真信号上也会出现（71.84 min 族就是这样）。
  · 唯一能定性的是**采样窗口函数**：
        W(f) = |Σ_k exp(2πi f t_k)|² / N²
    它只由帧时刻决定。W 大 ⇒ 那里的"噪声峰"天然加密 ⇒ 落在那里的一条候选先验极差。
  · 实测（D01.N31.0302，929 帧）：1 天混叠 W=0.216、478.9 min 0.029、9.92 min 0.0137，
    而真信号 71.84 min 只有 0.0001（比中位 0.0003 还低）。

判级（铁律 1：只标注，不剔除；剔除只在上报层做）：
    W ≥ 0.02          → ALIAS   不可信，上报层一律不报
    0.01 ≤ W < 0.02   → NEAR    需要 epoch PASS + 双 stamp 同周期 才进"待核"
    W < 0.01          → CLEAR   正常走后续（混源判据另算）

容差一律用频率：Δf = 0.25 μHz（≈2.4×(1/T)，T=110.8 d ⇒ 1/T=0.1045 μHz）。
**不要**用周期百分比——日混叠在频率轴等间距，百分比在短周期端过窄、长周期端过宽。
"""
from __future__ import annotations

import numpy as np

ALIAS_W = 0.02
NEAR_W = 0.01
TOL_UHZ = 0.25          # 找"最近的窗口峰"时的搜索半径
PEAK_STEP = 0.005       # 与 refine_peak 的格点一致


def window_power(t_sec, freqs_uhz, chunk=8000):
    """W(f)=|Σexp(2πi f t)|²/N²，t 秒、f μHz。返回与 freqs 同形的数组。"""
    t = np.asarray(t_sec, dtype=float)
    n = len(t)
    freqs = np.atleast_1d(np.asarray(freqs_uhz, dtype=float))
    out = np.empty(len(freqs), dtype=float)
    for i in range(0, len(freqs), chunk):
        f = freqs[i:i + chunk]
        ph = np.exp(2j * np.pi * np.outer(t * 1e-6, f))
        out[i:i + chunk] = np.abs(ph.sum(axis=0)) ** 2 / n ** 2
    return out


def verdict_of(w):
    if w is None or not np.isfinite(w):
        return None
    if w >= ALIAS_W:
        return 'ALIAS'
    if w >= NEAR_W:
        return 'NEAR'
    return 'CLEAR'


def nearest_peak(t_sec, f0, tol=TOL_UHZ, step=PEAK_STEP):
    """在 f0±tol 里找窗口峰，返回 (峰频 μHz, 峰功率 W)。用于填 alias_peak_min。"""
    if not np.isfinite(f0) or f0 <= 0:
        return None, None
    fg = np.arange(f0 - tol, f0 + tol + step, step)
    fg = fg[fg > 0]
    if not len(fg):
        return None, None
    w = window_power(t_sec, fg)
    k = int(np.argmax(w))
    return float(fg[k]), float(w[k])


def annotate(block, rows, t_sec=None, verbose=False):
    """给 rows 原地写 win_W / alias_verdict / alias_peak_min。返回 rows。

    只标注，不剔除（铁律 1）。剔除是 report_gate 的事。
    """
    if not rows:
        return rows
    t = t_sec if t_sec is not None else block._t()

    P = np.array([r.get('P_min') if r.get('P_min') else np.nan for r in rows], float)
    f = np.where(np.isfinite(P) & (P > 0), 1e6 / (P * 60.0), np.nan)
    ok = np.isfinite(f)
    w = np.full(len(rows), np.nan)
    if ok.any():
        w[ok] = window_power(t, f[ok])

    n_near = 0
    for i, r in enumerate(rows):
        wi = w[i]
        r['win_W'] = float(wi) if np.isfinite(wi) else None
        r['alias_verdict'] = verdict_of(wi)
        r['alias_peak_min'] = None
        # 只有在 NEAR/ALIAS 档才去定位峰，省算力
        if np.isfinite(wi) and wi >= NEAR_W:
            fp, wp = nearest_peak(t, float(f[i]))
            if fp:
                r['alias_peak_min'] = 1e6 / (fp * 60.0)
                n_near += 1

    if verbose:
        from collections import Counter
        c = Counter(r.get('alias_verdict') for r in rows)
        print(f'  窗口定标: {len(rows)} 条 '
              + ' '.join(f'{k}={v}' for k, v in sorted(c.items(), key=lambda x: str(x[0]))))
    return rows


# ── 参考窗口（老候选补算用）─────────────────────────────────────
_CACHE = {}


def load_reference(path='data/window_full.npz'):
    """可选：读预先算好的窗口曲线 npz，用于快速查窗口函数。

    文件里需要 ``fs`` 与 ``W`` 两个数组。没有该文件时返回 None，
    调用方改用窗口函数直接计算。
    """
    from pathlib import Path
    if path in _CACHE:
        return _CACHE[path]
    p = Path(path)
    if not p.is_absolute():
        p = Path(__file__).resolve().parents[1] / p
    if not p.exists():
        return None
    d = np.load(p)
    _CACHE[path] = (d['fs'], d['W'])
    return _CACHE[path]


def win_at(freqs_uhz, ref=None):
    """用参考窗口插值出 W(f)；没有参考曲线时返回 None。"""
    ref = ref or load_reference()
    if ref is None:
        return None
    fs, W = ref
    return np.interp(np.asarray(freqs_uhz, float), fs, W)
