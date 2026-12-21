# -*- coding: utf-8 -*-
"""分 epoch 一致性判据。

  原实现把两段数据各自按**同一个 P** 折叠再逐箱比相关。它对 P≳20 min 有效，因为
  110.8 d 基线 / P 的周期数少，LS 峰（Δf ≳ 1/T）引起的相位漂移还不到 1 个周期。
  到 P=10 min：基线上有 16,000 个周期，LS 分辨率 ΔP/P = Δf/f = 6.2e-5 ⇒ 漂移 ≈ 1 个周期
  ⇒ 两段的相位互不相关，r 掉到 0，判 FAIL。**这是判据失效，不是信号假**。
  实测：S 段 P<12 min 的候选 87% 判 FAIL（3,046/3,482），而 P 40–75 min 只有 15%。
  D01.S23.0401|1233（P=1102.7 真信号）在 9.95 min 那行正是 r=0.451 FAIL。

修法（P < SHORT_P_MIN 才走短周期分支，P ≥ SHORT_P_MIN 的算法一字未动）：
  1) 两段**各自独立**扫周期（f0 附近 ±K/T，K=2.5），得到 f1 / f2 与各自的
     振幅信噪比 sig_amp = R/(σ·√(2/N))（纯噪声下服从 Rayleigh(1)，门 4 ⇒ 虚警 3e-4）；
  2) 两段都过门 → 比周期：|Δf| ≤ K×(1/T1+1/T2) 判 PASS；
     两段都强（sig ≥ 8）却对不上 → FAIL；弱信号对不上 → UNCLEAR（不可判）；
  3) 只有一段过门：强段 sig ≥ 8 且弱段 < 强段/3 → FAIL（"只在半个基线上存在"与
     相干信号不相容）；否则 UNCLEAR；
  4) 两段都不过门 → UNCLEAR。
  epoch_r 在短周期分支改记"允许整体相位平移后的形状相关"——相位本就不可比，
  平移后的形状相关才是像样的一致性数。

  · 9.4–10.7 min 伪影族最强 150 颗：旧 FAIL 141 / PASS 8（假阳性）；新 PASS 0 / FAIL 5 / UNCLEAR 144
  · 注入短周期真信号（半振幅 0.10/0.06/0.03）：旧 PASS 197/194/171，新 PASS 197/190/141，
    FAIL 从 0/2/24 降到 0/1/5
  · 纯噪声 200 次：旧假 PASS 3，新 0
  · 长周期分支：551.7/1102.7/1440 min 注入，新旧逐条完全一致
"""
from __future__ import annotations

import numpy as np

try:
    from . import contracts as K
except ImportError:                     # pragma: no cover
    from dreams import contracts as K

EPOCH_GAP_DAYS = 5.0        # 相邻点间隔超过这个天数就切开
EPOCH_MIN_PTS = 60          # 一段少于这个点数不参与判据
EPOCH_R_MIN = 0.5           # 形状相关系数下限（**现在只作参考，不再判生死**）
EPOCH_MIN_BINS = 10         # 两段共同的非空相位箱下限


# ------------------------------------------------------------------
# 第一版沿用 EPOCH_GAP_DAYS=5，结果把连续六夜并成一段，整颗星只切出 2 段：
#   D02.S7.0204|9148（P=9.41 min，八夜实测相干度 0.973）→ n_ep=2、coh=0.629 → 误判 FAIL。
# 两段相隔 40–62 天，对 9.41 min 是几万个周期，相位早就不可比。
# 而 P=9.41 min 在一夜 8 h 里就有 ~51 个周期，单夜足以独立定出基波相位 ——
# 所以短周期要按夜切（gap=1 d），段数从 2 变成 8–10，相干度才回到 0.97 那一档。
# 长周期相反：P=1102.7 min = 18.4 h，一夜只有 0.43 个周期，单夜测不出相位，
# 必须 5 天合段才有信噪比。两条路各有物理依据，不能一刀切。
SHORT_EPOCH_GAP_DAYS = 0.4  # 短周期按夜切（< 白天 0.5–0.7 d 空档，> 夜内 72 s 采样）
SHORT_EPOCH_MIN_PTS = 40    # 短周期单夜点数门（八夜实测最少 56 点，40 留余量）

# ---------------------------------------------------------------
# 加这个门的直接原因：第一次上线新判据后 D02.S7.0104 的 PASS 从 19% 暴涨到 74%。
# 根因是长周期星（P=1102 min=18.4 h）被 gap=0.4 d 切成「一夜一段」，
# 而一夜 8 h 只有 0.43 个周期 —— _fundamental_phase 照样返回一个角度，
# 但那个角度只反映数据重心落在哪，不是真的峰位。各段的这种假相位还互相靠拢，
# 把相干度顶到 0.9 以上，于是全判 PASS。
# 物理上，少于约 3 个周期就无法稳定定出基波相位，强求等于编数字。
MIN_CYCLES_PER_EPOCH = 3.0


# 不稳定，不能说明这个周期信号是假的 —— DSCT 天生就是形状会变，它照样是真的。」
#
# 旧做法的病：verdict 直接由「两段折叠曲线相关 r >= 0.5」决定。于是
#   · 形状稳定但周期错的采样伪影 → r 高 → 误判 PASS
#   · 形状在变的真脉动（DSCT/多周期拍频）→ r 低 → 误判 FAIL
# 两个方向都错，而且后者正是本项目目标区（短周期小振幅）。
#
# 新做法只看**基波相位**：把每段各自折叠后取一次谐波相位 φ_i（atan2(Σy sin, Σy cos)），
# 再算各段之间的相干度 R = |mean e^{i2πφ_i}|。这与曲线形状无关 —— 只要峰位对齐，
# 形状再怎么变都算一致。R=0.973 是 D02.S7.0204 八夜实测值（真信号）。
# 形状相关 r 继续算，但只写进 epoch_r 供人参考，**不参与 verdict**。

#   采样伪影（9.76–9.90 min）coh = 0.067 / 0.198 / 0.288 / 0.467  ← 最高 0.467
#   真信号 D02.S7.0204|9148（P=9.41 min，八夜手算 0.973）coh = 0.708
#   长周期强信号（L/M 段 snr≥15，24 条）coh = 0.953–1.000
# 伪影与真信号之间有 0.467 → 0.708 的空隙，取 0.65 居中，两边都留余量。
EPOCH_COH_MIN = 0.65        # 相干度下限
EPOCH_COH_STRONG = 0.90     # 强相干（长周期主力实测 0.95–1.00）
EPOCH_AMP_RATIO_MAX = 3.0   # 各段基波振幅比上限（伪影各段振幅差异大）


SHORT_P_MIN = 20.0          # 分钟；低于此值走短周期分支
SHORT_SCAN_K = 2.5          # 细扫半宽 = K / T_epoch（T=该段跨度）⇒ 约 ±2.5 个分辨元
SHORT_SCAN_REL = 0.002      # 半宽下限（相对 f0），防止极短基线时窗口退化
SHORT_SCAN_N = 41           # 细扫格点
SHORT_SIG_MIN = 4.0         # 单段振幅信噪比门（Rayleigh 虚警 ~3e-4）
SHORT_SIG_STRONG = 8.0      # "强段"；只有一段强时靠它判 FAIL
SHORT_TOL_K = 1.0           # |Δf| ≤ K×(1/T1+1/T2) 视为同周期
SHORT_SHIFT_BINS = 20       # 形状相关（允许平移）用多少箱


def split_epochs(t_sec, gap_days=EPOCH_GAP_DAYS, min_pts=EPOCH_MIN_PTS):
    """按时间缺口切 epoch，返回布尔掩膜列表（时间升序）。"""
    t = np.asarray(t_sec, float)
    if len(t) < 2:
        return []
    order = np.argsort(t)
    day = (t[order] - t[order][0]) / 86400.0
    cut = np.where(np.diff(day) > gap_days)[0]
    groups = np.split(order, cut + 1)
    masks = []
    for g in groups:
        if len(g) >= min_pts:
            m = np.zeros(len(t), bool)
            m[g] = True
            masks.append(m)
    return masks


def _curve(t, mag, P_min, t0, nb=K.AMP_NBINS):
    """折叠成 nb 箱中位曲线。"""
    ph = (((t - t0) / (float(P_min) * 60.0)) % 1.0)
    idx = np.clip((ph * nb).astype(int), 0, nb - 1)
    by = np.full(nb, np.nan)
    for b in range(nb):
        m = idx == b
        if m.sum() >= 2:
            by[b] = float(np.median(mag[m]))
    return by


def _ls_scan(t, y, f0, half_hz=None, n=SHORT_SCAN_N):
    """f0 附近细扫。返回 (f_peak, power_peak, amp, sig_amp)。

      原先拿扫描窗内功率中位当本底，而窗宽按 ±0.5% 取 —— 在 P=18 min（f=900 μHz）
      时窗宽只有 ±4.5 μHz，比峰本身（1/T≈3.6 μHz）宽不了多少，中位被峰翼污染，
      sig 恒在 2 上下 ⇒ 强注入信号也被判「只有一段有信号」。实测 481/600 误杀。
      振幅口径：a=Σy·cos, b=Σy·sin ⇒ 振幅 R=2√(a²+b²)/N，误差 σ_R=σ·√(2/N)，
      纯噪声下 R/σ_R 服从 Rayleigh(1)，门 4 的虚警率 ≈ e^{-8} ≈ 3e-4。
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    T = float(t.max() - t.min())
    if half_hz is None:
        half_hz = max(SHORT_SCAN_K / max(T, 1.0), SHORT_SCAN_REL * f0)
    y0 = y - y.mean()
    sig_y = float(np.std(y0))
    den = len(y) * float(y0 @ y0)
    if den <= 0 or sig_y <= 0:
        return float('nan'), 0.0, 0.0, 0.0
    fs = np.linspace(f0 - half_hz, f0 + half_hz, n)
    arg = 2 * np.pi * fs[:, None] * t[None, :]
    a = np.cos(arg) @ y0
    b = np.sin(arg) @ y0
    pw = (a * a + b * b) / den
    j = int(np.argmax(pw))
    amp = 2.0 * float(np.hypot(a[j], b[j])) / len(y)
    sig_amp = amp / (sig_y * np.sqrt(2.0 / len(y)))
    return float(fs[j]), float(pw[j]), float(amp), float(sig_amp)


def _amp_of_curve(by):
    ok = np.isfinite(by)
    if ok.sum() < 4:
        return float('nan')
    return float(np.nanmax(by) - np.nanmin(by))


def _fundamental_phase(t, y, P_min):
    """给定周期下的一次谐波相位与振幅。

    对相位 φ = 2π·(t/P)，做 a=Σy·cosφ、b=Σy·sinφ，则
      φ_peak = atan2(b, a)/2π  （极值所在相位）
      amp    = 2·hypot(a,b)/N   （基波振幅）
    只看基波，因此**与曲线形状无关** —— 形状变了、峰位没变，相位就一致。
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    ph = 2.0 * np.pi * ((t / (float(P_min) * 60.0)) % 1.0)
    y0 = y - y.mean()
    a = float(np.sum(y0 * np.cos(ph)))
    b = float(np.sum(y0 * np.sin(ph)))
    n = max(len(y0), 1)
    return (np.arctan2(b, a) / (2.0 * np.pi)) % 1.0, 2.0 * float(np.hypot(a, b)) / n


def phase_coherence(t_sec, mag, P_min, masks):
    """各 epoch 之间的基波相位相干度。

    返回 dict(coh, n_epoch, phases, amps, amp_ratio, spread)。
      coh       = |mean e^{i2πφ_i}|，1=全对齐，0=随机
      spread    = 相位散布 max-min（以周期为单位）
      amp_ratio = 各段基波振幅 max/min
    """
    t = np.asarray(t_sec, float)
    y = np.asarray(mag, float)
    if not (np.isfinite(P_min) and float(P_min) > 0):
        return dict(coh=np.nan, n_epoch=0, phases=[], amps=[], amp_ratio=np.nan,
                    spread=np.nan)
    phases, amps, used = [], [], 0
    p_sec = float(P_min) * 60.0
    for m in masks:
        # masks 已经按 split_epochs 的 min_pts 过滤过，这里不再二次卡 60 点
        # （短周期单夜门是 40，二次检查会把合规的段又踢掉）
        if int(m.sum()) < 2:
            continue
        # ★ 段跨度必须覆盖至少 MIN_CYCLES_PER_EPOCH 个周期，否则相位不可信。
        #   否则长周期星被切成一夜晚段时，会返回一个只反映数据重心的假相位，
        #   各段假相位互相靠拢 ⇒ 相干度假高 ⇒ 全判 PASS（实测 PASS 19%→74%）。
        tseg = t[m]
        if float(tseg.max() - tseg.min()) < MIN_CYCLES_PER_EPOCH * p_sec:
            continue
        ph, amp = _fundamental_phase(tseg, y[m], P_min)
        if not np.isfinite(ph) or not np.isfinite(amp) or amp <= 0:
            continue
        phases.append(float(ph))
        amps.append(float(amp))
        used += 1
    if used < 2:
        return dict(coh=np.nan, n_epoch=used, phases=phases, amps=amps,
                    amp_ratio=np.nan, spread=np.nan)
    z = np.mean(np.exp(2j * np.pi * np.asarray(phases)))
    coh = float(abs(z))
    amps_a = np.asarray(amps)
    ratio = float(amps_a.max() / max(amps_a.min(), 1e-9))
    spread = float(np.max(phases) - np.min(phases))
    return dict(coh=coh, n_epoch=used, phases=phases, amps=amps,
                amp_ratio=ratio, spread=spread)


def _shift_corr(t, mag, P_min, masks, nb=SHORT_SHIFT_BINS):
    """允许整体相位平移后的形状相关（短周期专用）。

    相位不可比时，"两段折出来是不是同一条曲线"只能问到"差一个常数相位"为止。
    返回 (r_best, shift_bins)。
    """
    t = np.asarray(t, float)
    y = np.asarray(mag, float)
    t0 = float(t.min())
    curves = [_curve(t[m], y[m], P_min, t0, nb) for m in masks]
    curves = [c for c in curves if np.isfinite(c).sum() >= nb * 0.6]
    if len(curves) < 2:
        return float('nan'), 0
    best_r, best_k = float('nan'), 0
    for i in range(len(curves)):
        for j in range(i + 1, len(curves)):
            a, b = curves[i], curves[j]
            for k in range(nb):
                bb = np.roll(b, k)
                g = np.isfinite(a) & np.isfinite(bb)
                if g.sum() < nb * 0.6:
                    continue
                if np.nanstd(a[g]) < 1e-6 or np.nanstd(bb[g]) < 1e-6:
                    continue
                r = float(np.corrcoef(a[g], bb[g])[0, 1])
                if not np.isfinite(best_r) or r > best_r:
                    best_r, best_k = r, k
    return best_r, best_k


def _short_period_test(t_sec, mag, P_min, masks, nb=K.AMP_NBINS):
    """P < SHORT_P_MIN 的分支。返回 dict(r, n_epoch, verdict, **细节)。"""
    t = np.asarray(t_sec, float)
    y = np.asarray(mag, float)
    f0 = 1.0 / (float(P_min) * 60.0)
    per = []
    for m in masks:
        f, pw, amp, sig = _ls_scan(t[m], y[m], f0)
        per.append(dict(n=int(m.sum()), T=float(t[m].max() - t[m].min()),
                        f=f, power=pw, amp=amp, sigma_amp=amp / sig if sig else np.nan,
                        sig=sig))
    sigs = [p['sig'] for p in per]
    strong = [p for p in per if p['sig'] >= SHORT_SIG_MIN]
    r_shift, k_shift = _shift_corr(t, y, P_min, masks)

    if len(strong) >= 2:
        a, b = per[0], per[1]
        df = abs(a['f'] - b['f'])
        resol = 1.0 / max(a['T'], 1.0) + 1.0 / max(b['T'], 1.0)
        ok = df <= SHORT_TOL_K * resol
        if ok:
            v = 'PASS'
        elif min(sigs) >= SHORT_SIG_STRONG:
            v = 'FAIL'            # 两段都测得住，周期却对不上
        else:
            v = 'UNCLEAR'         # 周期差异在弱信号上不可判
        return dict(r=r_shift, n_epoch=len(per), verdict=v,
                    method='short-period/period-agreement' if ok
                    else 'short-period/period-disagree',
                    df_uhz=df * 1e6, tol_uhz=resol * SHORT_TOL_K * 1e6,
                    shift_bins=k_shift, epochs=per)
    if len(strong) == 1:
        best, worst = max(sigs), min(sigs)
        if best >= SHORT_SIG_STRONG and worst < best / 3.0:
            return dict(r=r_shift, n_epoch=len(per), verdict='FAIL',
                        method='short-period/one-epoch-only', shift_bins=k_shift,
                        epochs=per)
        return dict(r=r_shift, n_epoch=len(per), verdict='UNCLEAR',
                    method='short-period/one-weak-epoch', shift_bins=k_shift,
                    epochs=per)
    return dict(r=r_shift, n_epoch=len(per), verdict='UNCLEAR',
                method='short-period/no-signal', shift_bins=k_shift, epochs=per)


def epoch_consistency(t_sec, mag, P_min, gap_days=EPOCH_GAP_DAYS,
                      r_min=EPOCH_R_MIN, min_bins=EPOCH_MIN_BINS,
                      coh_min=EPOCH_COH_MIN, amp_ratio_max=EPOCH_AMP_RATIO_MAX):
    """返回 dict(r, coh, n_epoch, r_max_pair, verdict, method[, ...])。

    verdict: 'PASS' | 'FAIL' | 'NA' | 'UNCLEAR'

      verdict 由**基波相位相干度**决定，与曲线形状无关。
        coh >= coh_min 且 amp_ratio <= amp_ratio_max → PASS
        coh >= coh_min 但振幅各段差太多            → UNCLEAR（多为采样伪影）
        coh <  coh_min                              → FAIL
      形状相关 r 仍然算，但只写进 epoch_r 供人参考，不再判生死。
      短周期（P<SHORT_P_MIN）额外跑 _short_period_test 拿周期一致性作旁证，
      但它的结论不覆盖上面的相位判据。
    """
    t = np.asarray(t_sec, float)
    y = np.asarray(mag, float)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    if len(t) < EPOCH_MIN_PTS * 2:
        return dict(r=np.nan, coh=np.nan, n_epoch=0, r_max_pair=np.nan, verdict='NA')
    # ★ 切段间隔按周期选：短周期按夜切（单夜 51 个周期足够定相位），
    #   长周期保持 5 天（单夜不足 1 个周期，必须合并）。见 SHORT_EPOCH_GAP_DAYS 注释。
    is_short = bool(np.isfinite(P_min) and 0 < float(P_min) < SHORT_P_MIN)
    # 切段间隔必须随周期自适应，否则两头都出问题：
    #   · 长周期用 0.4 d → 每段不足 1 个周期 → 相位是假的（PASS 19%→74% 那次）
    #   · X 段（P=2928 min=2 d）用 5 d → 每段只有 2.5 个周期 → 也过不了 MIN_CYCLES 门
    # 所以下限取「至少覆盖 MIN_CYCLES 个周期所需跨度」的 1.2 倍，再与基准值取大。
    if is_short:
        gap_use = SHORT_EPOCH_GAP_DAYS
        min_pts_use = SHORT_EPOCH_MIN_PTS
    else:
        p_day = float(P_min) / 1440.0
        gap_use = max(gap_days, MIN_CYCLES_PER_EPOCH * p_day * 1.2)
        min_pts_use = EPOCH_MIN_PTS
    masks = split_epochs(t, gap_use, min_pts_use)
    if len(masks) < 2:
        return dict(r=np.nan, coh=np.nan, n_epoch=len(masks), r_max_pair=np.nan,
                    verdict='NA')

    # 形状相关（仅参考）
    t0 = float(t.min())
    curves = [_curve(t[m], y[m], P_min, t0) for m in masks]
    best = np.nan
    n_used = 0
    for i in range(len(curves) - 1):
        for j in range(i + 1, len(curves)):
            a, b = curves[i], curves[j]
            g = np.isfinite(a) & np.isfinite(b)
            if g.sum() < min_bins:
                continue
            if np.nanstd(a[g]) < 1e-6 or np.nanstd(b[g]) < 1e-6:
                continue
            r = float(np.corrcoef(a[g], b[g])[0, 1])
            n_used += 1
            if not np.isfinite(best) or r > best:
                best = r

    # 相位相干（决定 verdict）
    pc = phase_coherence(t, y, P_min, masks)
    coh = pc['coh']
    if not np.isfinite(coh):
        # 相位算不出来（段太少/振幅为零）→ 退回形状相关，并明示口径
        if n_used == 0:
            return dict(r=np.nan, coh=np.nan, n_epoch=len(masks),
                        r_max_pair=np.nan, verdict='NA')
        return dict(r=best, coh=np.nan, n_epoch=len(masks), r_max_pair=best,
                    verdict='PASS' if best >= r_min else 'FAIL',
                    method='shape-fallback(no-phase)')

    if coh >= coh_min:
        if np.isfinite(pc['amp_ratio']) and pc['amp_ratio'] > amp_ratio_max:
            verdict, method = 'UNCLEAR', 'phase-coherent/amp-mismatch'
        else:
            verdict = 'PASS'
            method = ('phase-coherent/strong' if coh >= EPOCH_COH_STRONG
                      else 'phase-coherent')
    else:
        verdict, method = 'FAIL', 'phase-incoherent'

    out = dict(r=best, coh=float(coh), n_epoch=len(masks), r_max_pair=best,
               verdict=verdict, method=method,
               coh_amp_ratio=(float(pc['amp_ratio'])
                              if np.isfinite(pc['amp_ratio']) else None),
               coh_spread=(float(pc['spread'])
                           if np.isfinite(pc['spread']) else None),
               coh_phases=[round(float(x), 4) for x in pc['phases']])
    # 短周期旁证：周期一致性（不覆盖 verdict）
    if np.isfinite(P_min) and 0 < float(P_min) < SHORT_P_MIN:
        try:
            sp = _short_period_test(t, y, P_min, masks)
            out['period_verdict'] = sp['verdict']
            out['period_method'] = sp.get('method')
            if 'df_uhz' in sp:
                out['df_uhz'] = sp['df_uhz']
                out['tol_uhz'] = sp['tol_uhz']
        except Exception:
            pass
    return out


def add_epoch_flags(rows, t_sec, mag_matrix, weight_matrix, r_min=EPOCH_R_MIN):
    """给 search_block 的 rows 就地补 epoch_r / epoch_coh / epoch_verdict。返回 rows。

      判据本身是"相干度 >= 0.65"，只存 PASS/FAIL 的话，事后既看不出这条离
      门槛多远（0.66 与 0.99 在表里一模一样），也无法复核阈值标定
      （实测伪影 0.07–0.47 / 真信号 0.708 / 长周期强信号 0.95–1.00）。
    """
    for r in rows:
        k = r.get('_row_idx')
        if k is None:
            r['epoch_r'] = None
            r['epoch_coh'] = None
            r['epoch_verdict'] = 'NA'
            r['epoch_src'] = None
            continue
        w = weight_matrix[k]
        m = w > 0
        if m.sum() < EPOCH_MIN_PTS:
            r['epoch_r'] = None
            r['epoch_coh'] = None
            r['epoch_verdict'] = 'NA'
            r['epoch_src'] = None
            continue
        ev = epoch_consistency(t_sec[m], mag_matrix[k][m], r['P_min'], r_min=r_min)
        r['epoch_r'] = None if not np.isfinite(ev['r']) else float(ev['r'])
        r['epoch_coh'] = (None if ev.get('coh') is None
                          or not np.isfinite(ev['coh']) else float(ev['coh']))
        r['epoch_verdict'] = ev['verdict']
        # 相位算不出来时 epoch_consistency 会退回形状相关（method 里写明），
        # 那种行的结论不是相位判据给的，必须如实标 'shape'。
        r['epoch_src'] = ('shape' if str(ev.get('method', '')).startswith('shape-fallback')
                          else 'phase')
    return rows
