# -*- coding: utf-8 -*-
"""分频段 GPU 周期搜索。

  全频段 5min–50h 单峰   → snr>8 出   98 颗，其中 P<120min 只有 3 颗
  中带 120–720min 单峰   → snr>8 出  140 颗   ← 比全频段还多
  原因：每颗星只取一个全局最强峰时，长周期真峰和短周期噪声峰互相顶掉。
  所以四段各自取峰，候选数约翻倍，而算力只从 2.2 s 涨到约 4 s/块。

★ 跨段 snr 不可比：snr = power/(ln(Nf)/n)，Nf 差 14 倍则 pexp 差 34%。
  排序一律用 power 或段内 rank。

★ 相位单位坑（付过代价）：freqs 单位是 μHz，必须乘 1e-6 转 Hz 再乘秒。
  漏乘会让相位放大 1e6 倍 = 随机，表现为已知 RR Lyr 一颗都检不出。
"""
from __future__ import annotations

import time

import numpy as np

from . import contracts as K
from . import epoch as E

_TORCH = None


def _torch():
    global _TORCH
    if _TORCH is None:
        import torch
        # ★ RTX 30 系是 Ampere，默认 TF32（尾数 10 位）会让大数加权求和掉精度
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
        _TORCH = torch
    return _TORCH


def device():
    torch = _torch()
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def ls_peaks(Yn, Wn, Tsec, freqs_uhz, batch=800):
    """归一化加权 LS 的全局最强峰。返回 (power, freq_uhz)。

    同一块所有星共享时间轴 ⇒ exp(-2πi f t) 只算一次（E 矩阵），
    这是整块能被一张 8 GB 卡一次吃下的原因。
    """
    torch = _torch()
    dev = device()
    T = np.asarray(Tsec, dtype=np.float64)
    fr = np.asarray(freqs_uhz, dtype=np.float64) * 1e-6      # ★ μHz → Hz
    arg = 2.0 * np.pi * fr[:, None] * T[None, :]
    E_re = torch.from_numpy(np.cos(arg).astype(np.float32)).to(dev)
    E_im = torch.from_numpy((-np.sin(arg)).astype(np.float32)).to(dev)
    del arg

    Ns = Yn.shape[0]
    best_p = np.zeros(Ns, dtype=np.float32)
    best_f = np.zeros(Ns, dtype=np.float32)
    for s in range(0, Ns, batch):
        e = min(s + batch, Ns)
        yb = torch.from_numpy(Yn[s:e]).to(dev)
        wb = torch.from_numpy(Wn[s:e]).to(dev)
        wy = wb * yb
        a_re = wy @ E_re.T
        a_im = wy @ E_im.T
        pw = a_re * a_re + a_im * a_im
        den = (wb.sum(dim=1, keepdim=True)) * ((wy * yb).sum(dim=1, keepdim=True))
        pw = pw / torch.clamp(den, min=1e-30)
        mp, mf = pw.max(dim=1)
        best_p[s:e] = mp.cpu().numpy()
        best_f[s:e] = np.asarray(freqs_uhz, dtype=np.float32)[mf.cpu().numpy()]
        del yb, wb, wy, a_re, a_im, pw
        if dev == 'cuda':
            torch.cuda.empty_cache()
    del E_re, E_im
    if dev == 'cuda':
        torch.cuda.empty_cache()
    return best_p, best_f


def refine_peak(y, w, tsec, f0, df=K.default_params()['refine_df'],
                half=K.default_params()['refine_half']):
    """在粗峰附近细扫。返回 (f_ref_uhz, power_ref)。"""
    fs = np.arange(f0 - half, f0 + half + df, df, dtype=np.float64)
    arg = 2.0 * np.pi * (fs * 1e-6)[:, None] * np.asarray(tsec, float)[None, :]
    a_re = (w * y) @ np.cos(arg).T
    a_im = (w * y) @ (-np.sin(arg)).T
    den = w.sum() * (w * y * y).sum()
    p = (a_re ** 2 + a_im ** 2) / max(den, 1e-30)
    i = int(np.argmax(p))
    return float(fs[i]), float(p[i])


def search_block(block, bands=None, params=None, verbose=False):
    """在一块上跑分频段搜索。返回 (rows, info)。

    rows: list[dict]，可直接喂给 db.write_cands
    """
    params = params or K.default_params()
    bands = tuple(bands or K.BANDS)
    if params.get('use_full_band'):
        bands = bands + (K.BAND_FULL,)

    t0 = time.time()
    mat = block.build_matrix()
    build_s = time.time() - t0
    Yc, Wn, Wf, Yf = mat['Yc'], mat['Wn'], mat['Wf'], mat['Yf']
    ngood, magmed = mat['ngood'], mat['magmed']
    ras, decs = mat['ras'], mat['decs']
    gids = block.global_ids       # 天体唯一身份；块内 star_id 只是序号，不能当身份
    Tsec = block._t()
    ok = ngood >= params.get('min_pts', K.MIN_PTS)

    rows = []
    band_info = []
    for band in bands:
        freqs = band.freqs()
        Nf = len(freqs)
        t1 = time.time()
        best_p, best_f = ls_peaks(Yc, Wn, Tsec, freqs)
        gpu_s = time.time() - t1

        snr, pexp = K.snr_normalized(best_p, Nf, ngood)
        snr = np.where(ok, snr, 0.0)
        per_coarse = np.where(best_f > 0, 1e6 / np.maximum(best_f, 1e-9) / 60.0, np.nan)

        # ★ 落盘门按段取：S 段 4（捞回 snr 4–8 的真目标），M/L/X 保持 8
        thr = params.get('snr_store_by_band', {}).get(
            band.key, params.get('snr_store', K.SNR_STORE))
        cand = np.where(ok & (snr > thr))[0]
        n_band_rows = 0
        for k in cand:
            y = Yc[k]
            w = Wf[k]
            f_ref, pow_ref = refine_peak(y, w, Tsec, float(best_f[k]),
                                         params.get('refine_df', 0.005),
                                         params.get('refine_half', 0.15))
            P_ref = 1e6 / f_ref / 60.0 if f_ref > 0 else np.nan
            wp = K.window_power(Tsec, f_ref)
            amp, abins = _amp_from_matrix(Yf[k], Wf[k], Tsec, P_ref)
            # 混叠标注：窗口功率高 或 周期落在 1/n 天族上（实测 720 min 边界效应）
            alias = bool(wp > K.WIN_ALIAS_THRESHOLD or band.alias_risk
                         or K.is_alias_period(P_ref))
            # 半周期判别：折叠 RMS(P) vs RMS(2P)
            m = Wf[k] > 0
            ev = (half_period_rms(Tsec[m], Yf[k][m], P_ref)
                  if m.sum() >= K.AMP_NBINS else
                  dict(rms_P=np.nan, rms_2P=np.nan, ratio=np.nan, verdict='UNCLEAR'))
            verdict = ev['verdict']
            # 分段折叠一致性：两个 epoch 各自的折叠曲线是否重合。
            # 真信号实测 r=0.89–0.98，同块 10 min 伪影 r≈0（见 dreams/epoch.py）。
            # 只做标注，不参与取舍（铁律 1：不剔源，只排队）。
            ep = (E.epoch_consistency(Tsec[m], Yf[k][m], P_ref)
                  if m.sum() >= E.EPOCH_MIN_PTS else
                  dict(r=np.nan, n_epoch=0, verdict='NA'))
            # 星等先落地成变量：深度分档与 zmag 列必须用**同一个数**，
            # 不许各算一遍（两次取 float 的写法迟早会分叉）。
            zmag_v = float(magmed[k]) if np.isfinite(magmed[k]) else None
            rows.append(dict(
                stamp=block.stamp, star_id=int(block.star_ids[k]),
                band_grp=band.key, cfg_hash='',
                _row_idx=k,                       # 块内矩阵行号，半周期检验要用
                global_id=int(gids[k]) if int(gids[k]) > 0 else None,
                ra=float(ras[k]) if np.isfinite(ras[k]) else None,
                dec=float(decs[k]) if np.isfinite(decs[k]) else None,
                zmag=zmag_v,
                n_good=int(ngood[k]),
                P_min=float(P_ref), P_coarse=float(per_coarse[k]),
                # 对外统一用天（内部一律分钟，换算只走 contracts）
                P_day=float(P_ref * K.DAYS_PER_MIN),
                P_day_true=float((P_ref * 2.0 if verdict == 'HALF' else P_ref)
                                 * K.DAYS_PER_MIN),
                power=float(best_p[k]), power_refine=float(pow_ref),
                snr_in=float(snr[k]), pexp=float(pexp[k]),
                win_power=float(wp),
                alias_flag=int(alias),
                amp=float(amp) if np.isfinite(amp) else None,
                amp_bins=int(abins),
                n_dips=None,
                half_ratio=float(ev['ratio']) if np.isfinite(ev['ratio']) else None,
                half_verdict=verdict,
                # 语义标记：'rms' = 旧 fold_rms 口径（ratio=rms_2P/rms_P，<0.85 判 HALF，
                # 已证明失效）；'power' = 新功率比口径（ratio=power_2P/power_P，>1.3 判 HALF）。
                # 两者方向相反，混用会得出完全相反的结论。apply_half_period_check 会覆盖。
                half_src='power',
                P_min_true=(float(P_ref * 2.0) if verdict == 'HALF'
                            else float(P_ref)),
                f_limit=float(block.f_limit),
                flag_src=f'DREAMS_{block.band}',
                # 深度分档：z>21.5 只打标不删（contracts.depth_zone 是唯一实现）。

                depth_zone=K.depth_zone(zmag_v),
                beyond_depth=K.beyond_depth(zmag_v),
                # 分段折叠一致性（只标注，db.write_cands 会自动忽略未知列）
                epoch_r=(float(ep['r']) if np.isfinite(ep['r']) else None),
                epoch_verdict=ep['verdict'],

                #   只存 PASS/FAIL 的后果：事后查不出这条离 0.65 多远，
                #   阈值标定（伪影 0.47 / 真信号 0.708）无从复核。
                epoch_coh=(None if ep.get('coh') is None
                           or not np.isfinite(ep['coh']) else float(ep['coh'])),
                # 相位算不出时 epoch_consistency 退回形状相关，如实标 'shape'
                epoch_src=('shape' if str(ep.get('method', '')).startswith('shape-fallback')
                           else ('phase' if ep['verdict'] != 'NA' else None)),
                epoch_n=ep['n_epoch'],
            ))
            n_band_rows += 1

        band_info.append(dict(band=band.key, p_min=band.p_min, p_max=band.p_max,
                              df=band.df_uhz, nfreq=Nf, gpu_s=round(gpu_s, 2),
                              n_cand_band=n_band_rows))
        if verbose:
            print(f'  {band.key} 段 P[{band.p_min:.0f},{band.p_max:.0f}]min '
                  f'Nf={Nf:,} 候选 {n_band_rows:3d}  {gpu_s:.1f}s')

    info = dict(stamp=block.stamp, build_s=round(build_s, 1),
                total_s=round(time.time() - t0, 1),
                n_star=len(block.meta), n_ls=int(ok.sum()),
                n_cand=len(rows), bands=band_info)
    # ★ 半周期检验（功率比口径）—— 必须在返回前、所有段都算完之后做。
    apply_half_period_check(rows, Yc, Wn, Tsec)
    return rows, info


def apply_half_period_check(rows, Yc, Wn, Tsec, thresh=1.30):
    """用**功率比**判半周期，改掉失效的 fold_rms 口径。

      ① `half_period_rms` 比的是折叠 RMS(P) 与 RMS(2P)。实测 616 颗候选的
         ratio 全落 1.000±0.006，一个 HALF 都判不出 —— RMS 被单点测光噪声
         主导，与折叠到 P 还是 2P 几乎无关。
      ② 更致命的是**结构问题**：S 段频率 138.9–3333 μHz ⇔ P=5–120 min。
         对 P>60 min 的候选，它的 2P 直接超出 120 min 上限，S 段里根本
         没有那个频率。所以 `fold_rms` 对 55–75 min 这一整片候选在原理上
         就不可能给出答案，不怪噪声。
      ③ 正确口径是 AGENTS 铁律 #2 写的：看 **P(2P)/P(P) 的功率比**。

    做法：对每条候选，在 P 与 2P 处各做一次窄带 LS（±1%，201 格），
    用同一个 `ls_peaks`，与主搜索口径一致。功率比 > thresh ⇒ 真实周期是 2P。
    全部只写标注字段，不改取舍（铁律 1：不剔源，只排队）。
    """
    if not rows:
        return
    import numpy as _np
    for r in rows:
        P = r.get('P_min')
        k = r.get('_row_idx')
        if k is None:
            continue
        k = int(k)
        if not (0 <= k < Yc.shape[0]):
            continue
        if not P or P <= 0:
            continue
        m = Wn[k] > 0
        if m.sum() < K.AMP_NBINS:
            continue
        f = 1.0 / (P * 60.0)                      # Hz
        y = Yc[k:k + 1]
        w = Wn[k:k + 1]
        try:
            p1, _ = ls_peaks(y, w, Tsec,
                             _np.linspace(f * 1e6 * 0.99, f * 1e6 * 1.01, 201))
            p2, _ = ls_peaks(y, w, Tsec,
                             _np.linspace(f * 0.5e6 * 0.99, f * 0.5e6 * 1.01, 201))
        except Exception:
            continue
        a, b = float(p1[0]), float(p2[0])
        if not (a > 0):
            continue
        ratio = b / a
        # 复用现有的 half_ratio / half_verdict 两列（旧值来自失效的 fold_rms），
        # 不新增表字段，避免动 schema
        r['half_ratio'] = ratio
        r['half_power'] = b
        if ratio > thresh:
            r['half_verdict'] = 'HALF'
            r['P_min_true'] = float(P * 2.0)
            r['P_day_true'] = float(P * 2.0 * K.DAYS_PER_MIN)
        elif ratio < 1.0 / thresh:
            r['half_verdict'] = 'BASE'
        else:
            r['half_verdict'] = 'UNCLEAR'


def _amp_from_matrix(y_row, w_row, Tsec, P_min):
    """从矩阵行算 20 箱中位峰谷振幅（C4 口径）。

    ★ 绝不用 p95-p5：实测高估 2–4 倍，会把类型判断（BLAP/DSCT/HDS）全搞反。
    ★ Tsec 是秒、P_min 是分钟，统一交给 contracts.amp_binned 换算。
    """
    if not np.isfinite(P_min) or P_min <= 0:
        return np.nan, 0
    m = w_row > 0
    if m.sum() < K.AMP_NBINS:
        return np.nan, 0
    return K.amp_binned(Tsec[m], y_row[m], P_min)


def fold_rms(t_sec, mag, p_min, nbins=K.AMP_NBINS):
    return K.fold_rms(t_sec, mag, p_min, nbins=nbins)


def half_period_rms(t_sec, mag, P_min, nbins=K.AMP_NBINS, gain_thresh=0.85):
    """用折叠 RMS 判半周期。返回 dict(rms_P, rms_2P, ratio, verdict)。

       （p10 0.994 / p50 1.000 / p90 1.006），一个 HALF 都判不出。
       原因：这块星 mag≈20.7，单点误差 ≈0.05 mag，而 amp 只有 0.1 mag，
       RMS 被测光噪声主导，与折叠到 P 还是 2P 基本无关。
       结论：在 DREAMS 的暗端（mag>20）这个判据没有分辨力。

    保留实现是为了在亮端（mag<19）试；暗端不要指望它。
    """
    if not np.isfinite(P_min) or P_min <= 0:
        return dict(rms_P=np.nan, rms_2P=np.nan, ratio=np.nan, verdict='UNCLEAR')
    r1 = K.fold_rms(t_sec, mag, P_min, nbins)
    r2 = K.fold_rms(t_sec, mag, 2.0 * P_min, nbins)
    if not np.isfinite(r1) or not np.isfinite(r2) or r1 <= 0:
        return dict(rms_P=r1, rms_2P=r2, ratio=np.nan, verdict='UNCLEAR')
    ratio = r2 / r1
    if ratio <= gain_thresh:
        verdict = 'HALF'
    elif ratio >= 1.0 / gain_thresh:
        verdict = 'BASE'
    else:
        verdict = 'UNCLEAR'
    return dict(rms_P=float(r1), rms_2P=float(r2), ratio=float(ratio),
                verdict=verdict)


def cross_band_double(rows, tol=0.03):
    """跨段一致性：同一颗星若在两段得到 P 与 ≈2P，真实周期取 2P。

    实测依据：star 5469 在 M 段得 719.8，L/X 段得 1423.2（比值 2.013）
              star 1400 在 M 段得 378.8，L 段得 821.9（比值 1.99）
    这是分频段架构的红利 —— 单段做不到，跨段免费得到。
    """
    from collections import defaultdict
    by_star = defaultdict(list)
    for r in rows:
        if r.get('P_min') and r['P_min'] > 0:
            by_star[(r['stamp'], r['star_id'])].append(r)
    for key, lst in by_star.items():
        if len(lst) < 2:
            continue
        Ps = sorted(lst, key=lambda r: r['P_min'])
        p_lo, p_hi = Ps[0], Ps[-1]
        ratio = p_hi['P_min'] / p_lo['P_min']
        if abs(ratio - 2.0) < tol * 2:
            # 高周期那个更接近基频
            p_hi['half_verdict_cross'] = 'BASE'
            p_hi['P_min_true'] = p_hi['P_min']
            p_lo['half_verdict_cross'] = 'HALF'
            p_lo['P_min_true'] = p_lo['P_min'] * 2.0
            p_lo['half_ratio_cross'] = float(ratio)
    return rows


def mark_artifact(rows, bands=None):
    """标采样伪影带（contracts.ARTIFACT_BANDS_MIN）。

    ★ 块内系统峰判据（mark_syspeak：同块 ≥3 颗星）抓不到跨块的全局伪影：
      9.6 min 那一族每块只落 1–2 颗，块内数量永远不够。必须用全库定标出来的
      固定频带过滤。只标注不删除。
    """
    bands = bands if bands is not None else K.ARTIFACT_BANDS_MIN
    for r in rows:
        p = r.get('P_min')
        r['artifact'] = int(bool(p) and any(lo <= p <= hi for lo, hi in bands))
    return rows


def mark_syspeak(rows, rel_tol=None, min_n=None, key='sysp_n'):
    """同块内 ≥min_n 个**不同的物理目标**落在同一周期上 → 标系统峰。

        周期相对差 ≤1e-5（≈一个 refine 格点，对 P_day 就是"六位小数相同"）+
        按混源簇去重（同一颗星被拆成几条 entry 只算一个目标）+
        **≥30 个物理目标**才算系统峰。

      1. 容差 2% 是"周期相近"，不是"同一周期"。2% 在 M/L/X 段会把整个长周期堆积
         链成一族（实测单族 315 颗，P 1484–1934 min）。
      2. 用 star_id 计数，把**同一颗星的多条 entry**当成多颗星：
         D01.N17.0503 的 1564/8233/19682 是同一个目标的 3 条 entry
         （blend_of 全是 1564，角距 0.0/0.48/0.57″），却被判成 sysp_n=3 的系统峰，
         把 amp=1.02 mag 的好候选直接压掉。
      3. min_n=3 太松：全库 97.4% 的候选都被标上，标签等于恒真。

    只标注不删除（宪法：不剔源）。
    """
    rel_tol = K.SYSP_REL_TOL if rel_tol is None else rel_tol
    min_n = K.SYSP_MIN_N if min_n is None else min_n
    n = len(rows)
    if n == 0:
        return rows
    P = np.array([r['P_min'] if r.get('P_min') else np.nan for r in rows], float)
    # 物理目标身份：同混源簇的条目算同一颗星（blend_of 由 dreams/blend.py 先写）
    phys = np.array([int(r.get('blend_of') or r['star_id']) for r in rows])
    order = np.argsort(np.where(np.isfinite(P), P, 1e12))
    groups, cur = [], []
    for i in order:
        if not np.isfinite(P[i]):
            continue
        if not cur or abs(P[i] - P[cur[-1]]) / P[cur[-1]] <= rel_tol:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    if cur:
        groups.append(cur)
    for g in groups:
        objs = {phys[i] for i in g}
        for i in g:
            rows[i][key] = len(objs) if len(objs) >= min_n else 0
            rows[i]['sysp'] = int(len(objs) >= min_n)
    for r in rows:
        r.setdefault('sysp', 0)
        r.setdefault(key, 0)
    return rows


def detect_syspeak(rows, band_grp, df_uhz, n_grid=None):
    """系统峰标注：同一频率格点内出现 ≥2 次即标（C6）。

      实测 snr 最高的 14 颗 P 全落 2709–2921 min（跨 ±4%），0.1% 窗口够不着。
    """
    n_grid = n_grid or K.SYSP_N_GRID
    if not rows:
        return rows
    f = np.array([1e6 / (r['P_min'] * 60.0) if r['P_min'] and r['P_min'] > 0 else np.nan
                  for r in rows], dtype=np.float64)
    g = np.where(np.isfinite(f), np.round(f / df_uhz).astype(np.int64), -1)
    from collections import Counter
    cnt = Counter(g.tolist())
    for i, r in enumerate(rows):
        gi = g[i]
        r['sysp'] = int(gi >= 0 and cnt[gi] >= 2)
        r['sysp_n'] = int(cnt[gi]) if gi >= 0 else 0
    return rows
