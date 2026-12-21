# -*- coding: utf-8 -*-
"""单目标周期复核：分频段 LS + 细扫 + 振幅 + 半周期 + 分 epoch 一致性。

替代历史上按目标写的 `q_amp_snr*.py` / `half_period.py` / `a_period_vs_epoch.py` /
`t_4304_refine.py` 这一类脚本。底层全部调用 `dreams/period.py` 的同一套函数，
不复制频率网格、不自己写振幅口径。

用法：

硬口径（与 dreams/contracts.py 一致）：
  · 频率单位 μHz；`ls_peaks` 内部已乘 1e-6
  · 振幅 = 20 箱中位曲线峰谷，不是 p95-p5
  · 半周期判据在暗端（mag>20）没有分辨力，结果只作参考
  · 跨段 snr 不可比，排序看 power
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

KIT = Path(__file__).absolute().parent
DR1 = KIT.parent
sys.path.insert(0, str(DR1))

from _common import print_rows  # noqa: E402


def cmd_scan(args) -> int:
    import numpy as np
    from dreams import contracts as K
    from dreams import epoch as E
    from dreams import period as P
    from dreams.fig import block_for_star

    b, idx = block_for_star(args.stamp, args.star, band=args.data_band,
                            allow_remote=not args.no_remote)
    if b is None:
        raise SystemExit("拿不到光变（缓存/本地 h5/远程都不行）")
    mat = b.build_matrix()
    Tsec = b._t()
    Yc, Wn, Wf, Yf = mat["Yc"], mat["Wn"], mat["Wf"], mat["Yf"]
    ngood = int(mat["ngood"][idx])
    y, w, yf, wf = Yc[idx], Wn[idx], Yf[idx], Wf[idx]
    m = wf > 0

    keys = [x.strip() for x in args.bands.split(",")] if args.bands else [x.key for x in K.BANDS]
    bands = [K.BAND_BY_KEY[k] for k in keys if k in K.BAND_BY_KEY]
    if not bands:
        raise SystemExit(f"未知频段 {args.bands}")

    out = []
    for band in bands:
        freqs = band.freqs()
        best_p, best_f = P.ls_peaks(Yc[[idx]], Wn[[idx]], Tsec, freqs)
        snr, _pexp = K.snr_normalized(best_p, len(freqs), np.array([ngood]))
        f_ref, pow_ref = P.refine_peak(y, wf, Tsec, float(best_f[0]),
                                       args.refine_df, args.refine_half)
        Pm = 1e6 / f_ref / 60.0 if f_ref > 0 else float("nan")
        amp, abins = P._amp_from_matrix(yf, wf, Tsec, Pm)
        wp = K.window_power(Tsec, f_ref)
        alias = bool(wp > K.WIN_ALIAS_THRESHOLD or band.alias_risk
                     or K.is_alias_period(Pm))
        half = (P.half_period_rms(Tsec[m], yf[m], Pm)
                if m.sum() >= K.AMP_NBINS else
                dict(ratio=float("nan"), verdict="NA"))
        ep = (E.epoch_consistency(Tsec[m], yf[m], Pm)
              if m.sum() >= E.EPOCH_MIN_PTS else
              dict(r=float("nan"), n_epoch=0, verdict="NA"))
        out.append({
            "band": band.key, "nfreq": len(freqs),
            "P_min": round(float(Pm), 6),
            "power": round(float(pow_ref), 6),
            "snr": round(float(snr[0]), 2),
            "amp": round(float(amp), 4) if np.isfinite(amp) else None,
            "win": round(float(wp), 4),
            "alias": "Y" if alias else "N",
            "half": half.get("verdict"),
            "half_ratio": (round(half["ratio"], 3)
                           if half.get("ratio") and np.isfinite(half["ratio"]) else None),
            "epoch_r": (round(float(ep["r"]), 3)
                        if ep.get("r") is not None and np.isfinite(ep.get("r", float("nan"))) else None),
            "epoch_n": ep.get("n_epoch"),
        })

    if args.json:
        print(json.dumps({"target": f"{args.stamp}|{args.star}",
                          "band": args.data_band, "n_good": ngood,
                          "rows": out}, ensure_ascii=False, indent=1))
        return 0

    print(f"目标 {args.stamp}|{args.star}   测光波段 {args.data_band}   "
          f"n_good={ngood}   采样 {len(Tsec)} 帧")
    print_rows(out, ["band", "nfreq", "P_min", "power", "snr", "amp",
                     "win", "alias", "half", "half_ratio", "epoch_r", "epoch_n"])
    best = max(out, key=lambda r: r["power"])
    print(f"\n最强峰: {best['band']} 段  P={best['P_min']} min  "
          f"amp={best['amp']}  power={best['power']}")
    print("注意：跨段 snr 不可比；半周期在 mag>20 时基本无分辨力。")
    return 0


def cmd_fold(args) -> int:
    from dreams import config as CFG
    from dreams.fig import figure_one
    out = Path(args.out) if args.out else CFG.FIG_DIR / \
        f"{args.stamp}_{args.star}_P{args.period:.6f}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    p = figure_one(args.stamp, args.star, args.period, str(out),
                   band=args.data_band, dpi=args.dpi,
                   allow_remote=not args.no_remote)
    print(f"P={args.period:.6f} min -> {p}")
    return 0


def _db_period(stamp, star):
    """可选：从环境变量 DREAMS_DB 指定的候选库读取周期（分钟）。"""
    import os
    import sqlite3
    db = Path(os.environ.get("DREAMS_DB", str(DR1 / "candidates.db")))
    if not db.is_file():
        return None, None
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        row = con.execute("select best_period from candidates where name=?",
                          (f"{stamp}|{star}",)).fetchone()
        con.close()
        if row and row[0]:
            return float(row[0]), str(db)
    except Exception as e:
        print(f"[period] 读 {db} 失败：{type(e).__name__}: {e}", file=sys.stderr)
    return None, None


def _load_lc(args):
    import numpy as np
    from dreams.fig import block_for_star
    b, idx = block_for_star(args.stamp, args.star, band=args.data_band,
                            allow_remote=not args.no_remote)
    if b is None:
        raise SystemExit("拿不到光变（缓存/本地 h5/远程都不行）")
    lc = b.lightcurve(idx, mode="ls")
    if lc is None or len(lc["t"]) < 20:
        raise SystemExit(f"有效点太少：{0 if lc is None else len(lc['t'])}")
    return np.asarray(lc["t"], float), np.asarray(lc["mag"], float), np.asarray(lc["emag"], float)


def cmd_prewhiten(args) -> int:
    """逐频预白化：主峰 → 残差 → 第二峰。"""
    import numpy as np
    from dreams import prewhiten as PW

    t, mag, emag = _load_lc(args)
    fmin = 1.0 / (args.pmax * 60.0)
    fmax = 1.0 / (args.pmin * 60.0)
    peaks, resid, stages = PW.prewhiten(t, mag, emag, fmin, fmax,
                                        n_iter=args.n, oversample=args.oversample,
                                        return_stages=True)
    ok = np.isfinite(mag) & (emag > 0)
    y_all, w_all, _ = PW._prepare(mag, emag)
    epoch = np.concatenate([[0], np.cumsum(np.diff(t) / 86400.0 > 30.0)])
    ep_ids = np.unique(epoch)
    # 只用 E1（最大的一段）和 E2 做“两段都在？”的粗查
    ep_pick = list(ep_ids[:2]) if len(ep_ids) >= 2 else list(ep_ids[:1])

    def epoch_power(i, p):
        segs = [((epoch == e) & ok) for e in ep_pick]
        res_i = stages[i] if i < len(stages) else resid
        out = []
        for seg in segs:
            if seg.sum() < 30 or not np.isfinite(res_i[seg]).all():
                out.append(None)
                continue
            yy = res_i[seg]
            ww = w_all[seg]
            yy = yy - (ww * yy).sum() / ww.sum()
            arg = 2.0 * np.pi * p["f_hz"] * t[seg]
            aa = (ww * yy) @ np.cos(arg)
            bb = (ww * yy) @ (-np.sin(arg))
            den = ww.sum() * (ww * yy * yy).sum()
            out.append(float((aa * aa + bb * bb) / max(den, 1e-30)))
        return out

    rows = []
    for i, p in enumerate(peaks):
        pe = epoch_power(i, p)
        rows.append(dict(i=i + 1, P_min=round(p["P_min"], 6),
                         power=round(p["power"], 5),
                         amp_mmag=round(p["amp_mmag"], 3),
                         amp_err_mmag=(round(p["amp_err_mmag"], 3)
                                       if np.isfinite(p["amp_err_mmag"]) else None),
                         fap=float(f"{p['fap']:.3g}"), n=p["n"],
                         P_E1=(round(pe[0], 4) if len(pe) > 0 and pe[0] is not None else None),
                         P_E2=(round(pe[1], 4) if len(pe) > 1 and pe[1] is not None else None)))
    rms = float(np.sqrt(np.average((resid[ok] - resid[ok].mean()) ** 2,
                                   weights=1.0 / emag[ok] ** 2))) * 1000.0

    out = dict(target=f"{args.stamp}|{args.star}", band=args.data_band,
               pmin=args.pmin, pmax=args.pmax, n_good=int(ok.sum()),
               n_epoch=len(ep_ids), epochs_used=[int(e) for e in ep_pick],
               peaks=rows, resid_rms_mmag=round(rms, 3))
    if args.selftest:
        st = PW.selftest(t, mag, emag, fmin, fmax, n_trials=args.selftest_trials,
                         amp_mmag=args.inject_amp)
        out["selftest"] = st
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
        return 0

    print(f"目标 {args.stamp}|{args.star}   n={int(ok.sum())}   "
          f"扫 {args.pmin}-{args.pmax} min   oversample={args.oversample}")
    print_rows(rows, ["i", "P_min", "power", "amp_mmag", "amp_err_mmag",
                      "fap", "n", "P_E1", "P_E2"])
    print(f"\n预白化后残差 RMS = {rms:.2f} mmag（加权）")
    if args.selftest:
        print(f"注入回收: {st['detected']}/{st['n_trials']} "
              f"({st['rate']*100:.0f}%)  注入振幅 {args.inject_amp} mmag")
    print("注意：第 2 个以后的 FAP 未校正预白化自由度，且未扣采样窗（1 d / 62 d 边带）。"
          "第二周期必须做窗口函数 + 分 epoch 复核后才能当结论。")
    return 0


def cmd_oc(args) -> int:
    """逐夜相位偏移 O-C：定偏移 → 拟合历表 → 出图。"""
    import numpy as np
    from dreams import oc

    if args.period:
        pmin, src = float(args.period), "--period"
    else:
        pmin, src = _db_period(args.stamp, args.star)
        if pmin is None:
            raise SystemExit("库里没有这颗星的周期，请用 --period 指定（分钟）")
    if not (0 < pmin < 100000):
        raise SystemExit(f"周期不合理：{pmin} min")

    t, mag, emag = _load_lc(args)
    if args.inject_lite:
        mag = oc.simulate(t, emag, pmin, lite_amp_s=args.inject_lite,
                          lite_period_d=args.inject_period_d)
        src += "   [注入模拟 LITE]"
    if args.selftest:
        st = oc.selftest(t, emag, pmin, dPdt=args.inject_dpdt)
        print(json.dumps(st, ensure_ascii=False, indent=1, default=str))

    res = oc.solve(t, mag, emag, pmin, order=2,
                   min_pts=args.min_points)
    ep = res["ephemeris"]
    P = res["P_min"] * 60.0
    shifts = res["shifts"]
    k0 = shifts[0]["tmid"] if shifts else 0.0
    rows = []
    for m in shifts:
        rows.append(dict(
            k=int(round((m["tmid"] - k0) / P)),
            t_day=round((m["tmid"] - k0) / 86400.0, 4),
            oc_s=round(m["delta"] * P, 1),
            err_s=(round(m["err"] * P, 1) if np.isfinite(m["err"]) else None),
            n=m["n"], depth=round(m["depth"], 3)))
    out = dict(target=f"{args.stamp}|{args.star}", band=args.data_band,
               P0_min=round(res["P0_min"], 6), P_min=round(res["P_min"], 6),
               period_src=src, ph_min=round(res["ph_min"], 4),
               depth=round(res["depth"], 3), n_points=res["n_points"],
               n_nights=len(shifts), coherence=res["coherence"],
               ephemeris=ep, shifts=rows)
    if not args.no_fig:
        out["fig"] = _plot_oc(args, res)
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
        return 0

    print(f"目标 {args.stamp}|{args.star}   P0={res['P0_min']:.6f} min（{src}）")
    print(f"细化后 P={res['P_min']:.6f} min   食深={res['depth']:.3f} mag   "
          f"夜数={len(shifts)}   n={res['n_points']}")
    print_rows(rows, ["k", "t_day", "oc_s", "err_s", "n", "depth"])
    if ep:
        print(f"\n线性项: ΔP = {ep['dP_s']:+.3f} ± {ep['dP_s_err']:.3f} s  "
              f"(P 修正 {ep['dP_s']/60:+.5f} min)")
        if "dPdt" in ep:
            print(f"二次项: dP/dt = {ep['dPdt']:+.3e} ± {ep['dPdt_err']:.3e}   "
                  f"显著度 {ep.get('significance', float('nan')):.2f}σ   "
                  f"拟合 rms {ep['rms_s']:.1f} s")
        print(f"逐夜自洽度: 约化 χ²={res['coherence']:.2f}（≈1 才自洽；"
              f">>1 可能是真变化，也可能是折叠/混源有问题）")
        print("读法：二次项 > 3σ 才可谈周期变化；3 簇点分不清‘长期变化’和‘长周期第三体’。")
    if out.get("fig"):
        print(f"\nO-C 图 -> {out['fig']}")
    return 0


def _plot_oc(args, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    ep = res["ephemeris"]
    shifts = res["shifts"]
    P = res["P_min"] * 60.0
    k0 = shifts[0]["tmid"]
    k = np.array([(m["tmid"] - k0) / P for m in shifts])
    oc = np.array([m["delta"] * P for m in shifts], float)
    er = np.array([m["err"] * P for m in shifts], float)
    good = np.isfinite(er) & (er > 0)
    # 只画线性历表；二次项只有在 >3σ 时才叠虚线
    # （3 簇点里 E2/E3 只差 3 天，二次项本质上是外推，画满全区间会误导）
    w = np.where(good, 1.0 / np.maximum(er, 1e-9) ** 2, 0.0)
    A = np.column_stack([np.ones(good.sum()), k[good]])
    coef_lin = np.linalg.solve(A.T @ (A * w[good][:, None]), A.T @ (w[good] * oc[good]))
    lin_all = coef_lin[0] + coef_lin[1] * k
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 5.2),
                                   gridspec_kw=dict(height_ratios=[2, 1]))
    ax1.errorbar(k[good], oc[good], yerr=er[good], fmt="o", ms=3, lw=0.8,
                 color="crimson", ecolor="0.6", capsize=0, zorder=3,
                 label="逐夜 O−C")
    ax1.axhline(0, color="0.5", lw=0.8, ls="--")
    kk = np.linspace(k.min(), k.max(), 400)
    ax1.plot(kk, coef_lin[0] + coef_lin[1] * kk, "-", color="navy", lw=1.2,
             label="线性历表")
    if ep and ep.get("significance", 0) > 3:
        c = ep["coef"]
        tr = ep["t_ref"]
        t = k0 + kk * P
        dt = t - tr
        yy = c[0] + c[1] * dt + c[2] * dt * dt
        ax1.plot(kk, yy, "--", color="darkgreen", lw=1.0,
                 label="二次项（>3σ）")
        dt_pt = (k0 + k * P) - tr
        resid = oc - (c[0] + c[1] * dt_pt + c[2] * dt_pt ** 2)
    else:
        resid = oc - lin_all
    ax1.legend(fontsize=7, loc="best")
    ax2.errorbar(k[good], resid[good], yerr=er[good], fmt="o", ms=3, lw=0.8,
                 color="0.3", ecolor="0.7", capsize=0)
    ax2.axhline(0, color="0.5", lw=0.8, ls="--")
    ax2.set_xlabel("周期序号 k（相对第一夜）")
    ax2.set_ylabel("残差 (s)")
    ax1.set_ylabel("O−C (s)")
    # 上轴给天数：DREAMS 是 3 个 epoch，k 会跳过 62 d 空档，光看 k 会以为“点丢了”
    sec = ax1.secondary_xaxis("top", functions=(lambda kk0: kk0 * P / 86400.0,
                                                lambda dd: dd * 86400.0 / P))
    sec.set_xlabel("天（相对第一夜）", fontsize=7)
    sec.tick_params(labelsize=6)
    ax1.set_title(f"{args.stamp}|{args.star}  O−C   P={res['P_min']:.5f} min  "
                  f"N={len(shifts)}" + ("   [注入模拟]" if args.inject_lite else ""),
                  fontsize=9)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.25, lw=0.4)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    from dreams import config as CFG
    out = Path(args.out) if args.out else CFG.FIG_DIR / \
        f"{args.stamp}_{args.star}_oc.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi)
    plt.close(fig)
    return str(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="单目标周期复核")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan")
    s.add_argument("stamp")
    s.add_argument("star", type=int)
    s.add_argument("--bands", help="S,M / 默认全部")
    s.add_argument("--data-band", default="z", help="测光波段（默认 z）")
    s.add_argument("--refine-df", type=float, default=0.005)
    s.add_argument("--refine-half", type=float, default=0.15)
    s.add_argument("--no-remote", action="store_true")
    s.add_argument("--json", action="store_true")

    f = sub.add_parser("fold")
    f.add_argument("stamp")
    f.add_argument("star", type=int)
    f.add_argument("--period", type=float, required=True, help="分钟")
    f.add_argument("--data-band", default="z")
    f.add_argument("--out")
    f.add_argument("--dpi", type=int, default=110)
    f.add_argument("--no-remote", action="store_true")

    pw = sub.add_parser("prewhiten", help="逐频预白化：主峰 → 残差 → 第二峰")
    pw.add_argument("stamp")
    pw.add_argument("star", type=int)
    pw.add_argument("--pmin", type=float, default=5.0, help="最短周期（分钟）")
    pw.add_argument("--pmax", type=float, default=720.0, help="最长周期（分钟）")
    pw.add_argument("--n", type=int, default=3, help="预白化轮数")
    pw.add_argument("--oversample", type=float, default=5.0)
    pw.add_argument("--data-band", default="z")
    pw.add_argument("--no-remote", action="store_true")
    pw.add_argument("--selftest", action="store_true", help="注入回收检验")
    pw.add_argument("--selftest-trials", type=int, default=10)
    pw.add_argument("--inject-amp", type=float, default=5.0, help="注入振幅 mmag")
    pw.add_argument("--json", action="store_true")

    oc = sub.add_parser("oc", help="逐夜相位偏移 O-C：定偏移 → 拟合历表 → 出图")
    oc.add_argument("stamp")
    oc.add_argument("star", type=int)
    oc.add_argument("--period", type=float, help="周期（分钟）；未给时读 DREAMS_DB 指定的候选库")
    oc.add_argument("--min-points", type=int, default=20, help="每夜最少点数")
    oc.add_argument("--data-band", default="z")
    oc.add_argument("--no-remote", action="store_true")
    oc.add_argument("--no-fig", action="store_true", help="不出图")
    oc.add_argument("--out", help="O-C 图路径；默认写入 DREAMS_FIG_DIR")
    oc.add_argument("--dpi", type=int, default=120)
    oc.add_argument("--selftest", action="store_true", help="注入已知 dP/dt 自检")
    oc.add_argument("--inject-dpdt", type=float, default=1e-6)
    oc.add_argument("--inject-lite", type=float, default=0.0,
                    help="注入模拟光行时半振幅（秒），配合 --inject-period-d")
    oc.add_argument("--inject-period-d", type=float, default=50.0,
                    help="注入光行时周期（天）")
    oc.add_argument("--json", action="store_true")

    args = ap.parse_args()
    if args.cmd == "scan":
        return cmd_scan(args)
    if args.cmd == "fold":
        return cmd_fold(args)
    if args.cmd == "prewhiten":
        return cmd_prewhiten(args)
    return cmd_oc(args)


if __name__ == "__main__":
    raise SystemExit(main())
