# -*- coding: utf-8 -*-
"""Fold a light curve by phase and compute shape features.

Features: Fourier R21 / R31 / phi21, skew, rise time, number of minima,
primary/secondary eclipse depth, flatness.
"""
from __future__ import annotations

import numpy as np

NB = 50


def _fold_feats(t, mag, P):
    ph = (t % P) / P
    bins = np.linspace(0, 1, NB + 1)
    idx = np.clip(np.digitize(ph, bins) - 1, 0, NB - 1)
    med = np.full(NB, np.nan)
    for b in range(NB):
        s = idx == b
        if s.sum() >= 3:
            med[b] = np.median(mag[s])
    good = np.isfinite(med)
    if good.sum() < NB // 2:
        return None
    if (~good).any():
        med = np.interp(np.arange(NB), np.flatnonzero(good), med[good])

    kern = np.array([1., 2., 3., 2., 1.])
    kern /= kern.sum()
    sm = sum(kern[j] * np.roll(med, j - 2) for j in range(5))
    sigma = float(1.4826 * np.median(np.abs(med - sm)))
    base = float(np.percentile(sm, 90))
    amp = base - float(np.percentile(sm, 10))
    if amp <= 0:
        return None
    dmin = max(0.05 * amp, 2.5 * sigma, 0.01)
    raw = []
    for b in range(NB):
        l = sm[(b - 1) % NB]
        r = sm[(b + 1) % NB]
        if sm[b] <= l and sm[b] <= r:
            raw.append(b)
    clusters = []
    for b in sorted(raw):
        if clusters and b - clusters[-1][-1] <= 2:
            clusters[-1].append(b)
        else:
            clusters.append([b])
    if len(clusters) > 1 and (clusters[0][0] + NB - clusters[-1][-1]) <= 2:
        clusters[0] = clusters[-1] + clusters[0]
        clusters.pop()
    mins = []
    for cl in clusters:
        b = min(cl, key=lambda x: sm[x])
        depth = base - sm[b]
        if depth > dmin:
            mins.append((depth, b / NB))
    mins.sort(reverse=True)
    n_min = len(mins)
    d1 = mins[0][0] if n_min else 0.0
    d2 = mins[1][0] if n_min >= 2 else 0.0
    if n_min >= 2:
        sep = abs(mins[0][1] - mins[1][1])
        sep = min(sep, 1 - sep)
    else:
        sep = np.nan
    flat = float(np.mean(np.abs(sm - base) < 0.02))

    y = sm - sm.mean()
    A, PH = [], []
    for k in (1, 2, 3):
        c = np.cos(2 * np.pi * k * np.arange(NB) / NB)
        s = np.sin(2 * np.pi * k * np.arange(NB) / NB)
        ak = 2 * np.mean(y * c)
        bk = 2 * np.mean(y * s)
        A.append(float(np.hypot(ak, bk)))
        PH.append(float(np.arctan2(-bk, ak)))
    A1 = A[0]
    R21 = A[1] / A1 if A1 > 0 else 0.0
    R31 = A[2] / A1 if A1 > 0 else 0.0
    phi21 = float((PH[1] - 2 * PH[0]) % (2 * np.pi))

    sd = float(np.std(med))
    skew = float(np.mean((med - med.mean()) ** 3) / sd ** 3) if sd > 0 else 0.0
    imin = int(np.argmin(sm))
    imax = int(np.argmax(sm))
    rise = float(((imax - imin) % NB) / NB)
    return dict(amp=amp, A1=A1, R21=R21, R31=R31, phi21=phi21, skew=skew,
                rise=rise, n_min=n_min, d1=d1, d2=d2, sep=sep, flat=flat)
