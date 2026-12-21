# -*- coding: utf-8 -*-
r"""下降支曲率检索：找「下降段向上鼓（突起）/肩部/凹陷」的折叠光变。

这类形态没有局部极值，只是下降支中段斜率变缓、相对弦向上鼓；
用带符号的二阶导 / 斜率剖面检索。

判据（全部在相位折叠后的中位曲线上算，不是逐点）：
  · 折叠 (t % P)/P，40 箱中位，只用实测箱（每箱 >=3 点；有效箱 <85% 直接丢）
  · 5 箱循环平滑
  · 最亮箱 -> 最暗箱 为下降弧，弧长 0.1~0.95 周期，归一化 x 0~1
  · slope = dm/dx；中段(|x-0.5|<0.35)斜率 / 全弧中位斜率 = curv_ratio
        <1 中段变缓 = 突起（凸）；>1 中段更陡 = 凹陷（凹）
  · bulge = 中段「弦 - 曲线」最大值（mag，正 = 比弦亮 = 突起）
    sag    = 中段「曲线 - 弦」最大值（mag，正 = 比弦暗 = 凹陷）
  · bump  = 下降弧内部局部亮极大（find_peaks(-y)）的最大 prominence（严格鼓包）
  · 噪声底 sigma_bin = 点相对平滑曲线的 MAD / sqrt(下降弧每箱点数)
  · bulge_snr / bump_snr = 幅度 / sigma_bin
  · 分 epoch（>20 d 切段）各算一次，记 n_ep_bulge（同名同号复现的 epoch 数）

用法::

    python scripts/decline.py show D02.N1.0303 1428 --period 921.62
    python scripts/decline.py scan --quality quality_all.parquet --grade A --limit 3000 --workers 8
    python scripts/decline.py top cache/decline/decline_A.parquet --limit 30

说明：
  · 批量扫描只用本地单星缓存（DREAMS_STAR_CACHE_DIR），不联网；缺缓存的星跳过并计数。
  · 时间用 npz 里的原始 mjd（天）；最终候选建议再用 period.py 重定周期并做 lt 改正。
  · 这是排队工具，输出带符号的形态量，排前面的仍需 known.py 检查和核验。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

import numpy as np
import pandas as pd

KIT = Path(__file__).absolute().parent
ROOT = KIT.parent
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(ROOT))

from _common import print_rows  # noqa: E402
from dreams import config as CFG  # noqa: E402

CACHE = CFG.STAR_CACHE_DIR
QUALITY = Path(os.environ.get("DREAMS_QUALITY_TABLE", str(CFG.ROOT / "quality_all.parquet")))
DEFAULT_OUT = CFG.CACHE_DIR / "decline"
NB = 40
MIN_PER_BIN = 3
MIN_VALID_FRAC = 0.85
EPOCH_GAP = 20.0
SMOOTH_KERN = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0


# ---------------------------------------------------------------- data
def cache_path(stamp: str, star_id: int, band: str = "z") -> Path:
    return CACHE / f"{stamp}_{int(star_id)}_{band}.npz"


def load_lc(path) -> tuple[np.ndarray, np.ndarray] | None:
    """读两种 npz，返回 (t 天, mag)；失败返回 None。

    NADC 单星缓存：mjd / obs(flux_diff, ferr, flag, image_idx) / attrs[0]=零点
    西湖单星缓存：z_t / z_m / z_g
    """
    try:
        z = np.load(path, allow_pickle=False)
    except Exception:                                        # noqa: BLE001
        return None
    try:
        if "mjd" in z.files and "obs" in z.files:
            mjd = np.asarray(z["mjd"], float)
            o = z["obs"]
            meta = z["meta"]
            attrs = np.asarray(z["attrs"], float)
            fb = float(meta["flux_base"][0])
            mz = float(attrs[0])
            if not np.isfinite(fb) or fb <= 0 or not np.isfinite(mz):
                return None
            flux = fb - o["flux_diff"].astype(np.float64)
            with np.errstate(invalid="ignore", divide="ignore"):
                mag = mz - 2.5 * np.log10(flux)
            ok = ((o["flag"] <= 1) & np.isfinite(mag) & np.isfinite(flux)
                  & (flux > 0.2 * fb))
            t = mjd[o["image_idx"]][ok]
            mag = mag[ok]
        elif "z_t" in z.files and "z_m" in z.files:
            t = np.asarray(z["z_t"], float)
            mag = np.asarray(z["z_m"], float)
            g = np.asarray(z["z_g"]) if "z_g" in z.files else np.zeros(len(t), int)
            ok = (g == 0) & np.isfinite(t) & np.isfinite(mag)
            t, mag = t[ok], mag[ok]
        else:
            return None
    finally:
        z.close()
    if len(t) < 80:
        return None
    t = np.asarray(t, float)
    t = t - np.nanmin(t)
    order = np.argsort(t)
    return t[order], np.asarray(mag, float)[order]


def split_epochs(t: np.ndarray, gap: float = EPOCH_GAP) -> list[np.ndarray]:
    if len(t) < 10:
        return []
    cut = np.flatnonzero(np.diff(t) > gap) + 1
    return [s for s in np.split(np.arange(len(t)), cut) if len(s) >= 60]


# ---------------------------------------------------------------- metric
def _circ_smooth(x: np.ndarray) -> np.ndarray:
    """先 3 箱中位（去单箱尖刺）再 5 箱 [1,2,3,2,1] 平滑。

    不用更宽的 SG：窗 9/40 箱 = 0.22 相位，会把肩部本身抹平。
    """
    from scipy.ndimage import median_filter
    x = median_filter(x, size=3, mode="wrap")
    return sum(SMOOTH_KERN[j] * np.roll(x, j - 2) for j in range(5))


def _binned(ph: np.ndarray, m: np.ndarray, nb: int):
    idx = np.clip((ph * nb).astype(int), 0, nb - 1)
    counts = np.bincount(idx, minlength=nb)
    order = np.argsort(idx, kind="stable")
    ms = m[order]
    med = np.full(nb, np.nan)
    pos = 0
    for b in range(nb):
        c = counts[b]
        if c >= MIN_PER_BIN:
            med[b] = np.median(ms[pos:pos + c])
        pos += c
    return med, counts, idx


def fold_metric(t: np.ndarray, m: np.ndarray, P_day: float, nb: int = NB,
                return_curve: bool = False):
    """折叠形态量。返回 dict；有效箱不足或弧长异常返回 None。"""
    if not (P_day > 0) or len(t) < 60:
        return None
    ph = (t % P_day) / P_day
    med, counts, idx = _binned(ph, m, nb)
    valid = np.isfinite(med)
    n_valid = int(valid.sum())
    if n_valid < MIN_VALID_FRAC * nb:
        return None
    if not valid.all():
        med = np.interp(np.arange(nb), np.flatnonzero(valid), med[valid])
    sm = _circ_smooth(med)
    from scipy.signal import find_peaks

    # 深极小：只认深度 > max(8% 全振幅, 0.02 mag) 的极小。
    # `_fold_feats` 的 dmin 在暗端会把 0.02 mag 的噪声起伏数成极小，
    # 导致 88% 的 A 级被塞进 multi；这里给一个更硬的分桶口径。
    amp_cycle = float(np.max(sm) - np.min(sm))
    # 窄食判别：低于半深的相位占比。食双星 ~0.1–0.2，宽下降脉动体 ~0.4–0.5。
    faint_frac = float(np.mean(sm >= (np.min(sm) + 0.5 * amp_cycle)))
    prom_thr = max(0.08 * amp_cycle, 0.02)
    pk3, pr3 = find_peaks(-np.r_[sm, sm, sm], prominence=prom_thr)
    deep = [(int(i) - nb, float(p)) for i, p in zip(pk3, pr3["prominences"])
            if nb <= i < 2 * nb]
    deep.sort(key=lambda z: -z[1])
    n_min_deep = len(deep)
    if n_min_deep >= 2:
        sep_deep = abs(deep[0][0] - deep[1][0]) / nb
        sep_deep = min(sep_deep, 1.0 - sep_deep)
        d1_deep, d2_deep = deep[0][1], deep[1][1]
    else:
        sep_deep = np.nan
        d1_deep = deep[0][1] if deep else 0.0
        d2_deep = 0.0

    i_max = int(np.argmin(sm))          # brightest (mag min)
    i_min = int(np.argmax(sm))          # faintest (mag max)
    L = (i_min - i_max) % nb            # decline arc, forward in phase
    if L < 3 or L > nb - 1:
        return None
    arc = [(i_max + k) % nb for k in range(L + 1)]
    y = sm[arc]
    x = np.linspace(0.0, 1.0, len(y))
    slope = np.gradient(y, x)

    mid = (x >= 0.15) & (x <= 0.85)
    if mid.sum() < 5:
        return None

    def _ms(lo, hi):
        w = (x >= lo) & (x <= hi)
        return float(np.median(slope[w])) if w.sum() else np.nan

    # 肩部必须是**中间局部变缓**：中段斜率同时低于两端（允许 5% 容差），
    # 否则普通「圆峰/圆谷」也会被两端平均判成肩部。强度按较陡一端归一。
    s_start, s_mid, s_end = _ms(0.05, 0.20), _ms(0.35, 0.65), _ms(0.80, 0.95)
    ref = max(s_start, s_end) if np.isfinite(s_start) and np.isfinite(s_end) else np.nan
    if np.isfinite(ref) and ref > 0:
        val = 1.0 - s_mid / ref
        dip = (s_mid < 0.95 * s_start) and (s_mid < 0.95 * s_end)
        shoulder = val if dip else -abs(val)
        curv_ratio = s_mid / ref
    else:
        shoulder, curv_ratio = np.nan, np.nan

    chord = y[0] + (y[-1] - y[0]) * x
    dev = chord - y                       # + = brighter than chord
    bulge = float(np.max(dev[mid]))
    sag = float(np.max(-dev[mid]))
    amp_arc = float(y[-1] - y[0])
    bulge_frac = bulge / amp_arc if amp_arc > 0 else np.nan

    # strict local bright maximum inside the decline
    pk, props = find_peaks(-y, prominence=0.0)
    keep = [(i, p) for i, p in zip(pk, props["prominences"])
            if 1 <= i <= len(y) - 2 and mid[i]]
    if keep:
        j = int(np.argmax([p for _, p in keep]))
        bump_prom = float(keep[j][1])
        bump_x = float(x[keep[j][0]])
    else:
        bump_prom, bump_x = 0.0, np.nan

    # noise from point residuals against the smoothed curve
    xp = (np.arange(nb) + 0.5) / nb
    xp3 = np.r_[xp - 1.0, xp, xp + 1.0]
    sm3 = np.r_[sm, sm, sm]
    model = np.interp(ph, xp3, sm3)
    resid = m - model
    sigma = float(1.4826 * np.median(np.abs(resid - np.median(resid))))
    occ = counts[[a for a in arc[:-1]]]
    occ = occ[occ > 0]
    sigma_bin = sigma / np.sqrt(max(float(np.median(occ)), 1.0)) if sigma > 0 else np.nan

    d = dict(
        P_day=float(P_day), nb=nb, n_bins_valid=n_valid,
        arc_len=float(L / nb), cov=float(np.mean(valid[[a for a in arc[:-1]]])),
        curv_ratio=float(curv_ratio), shoulder=float(shoulder),
        s_start=s_start, s_mid=s_mid, s_end=s_end,
        bulge=bulge, sag=sag, bulge_frac=float(bulge_frac),
        bump_prom=bump_prom, bump_x=bump_x,
        sigma=sigma, sigma_bin=float(sigma_bin),
        bulge_snr=float(bulge / sigma_bin) if sigma_bin and sigma_bin > 0 else np.nan,
        bump_snr=float(bump_prom / sigma_bin) if sigma_bin and sigma_bin > 0 else np.nan,
        phase_max=float((i_max + 0.5) / nb), phase_min=float((i_min + 0.5) / nb),
        amp_arc=amp_arc, amp_cycle=amp_cycle, prom_thr=prom_thr,
        faint_frac=faint_frac,
        n_min_deep=n_min_deep, sep_deep=float(sep_deep),
        d1_deep=d1_deep, d2_deep=d2_deep,
        d2_d1_deep=float(d2_deep / max(d1_deep, 1e-9)),
    )
    if return_curve:
        d["curve"] = dict(phase=[(a + 0.5) / nb for a in arc], mag=y.tolist(),
                          slope=slope.tolist(), x=x.tolist(), chord=chord.tolist(),
                          ph=ph, mag_pts=m, counts=counts.tolist())
    return d


def norm_curve(curve, n: int = 21):
    """下降弧「相对弦的偏离」归一化：dev=(弦-曲线)/总落差，正=比弦亮。

    比直接归一化曲线更特异：直线下降 dev≈0，肩部/鼓包才有固定形状。
    """
    y = np.asarray(curve["mag"], float)
    x = np.asarray(curve["x"], float)
    if len(x) < 5 or not np.isfinite(y).all():
        return None
    xx = np.linspace(0.0, 1.0, n)
    z = np.interp(xx, x, y)
    rng = z[-1] - z[0]
    if not np.isfinite(rng) or abs(rng) < 1e-6:
        return None
    chord = z[0] + (z[-1] - z[0]) * xx
    return (chord - z) / rng


def epoch_metric(t, m, P_day, nb=NB) -> dict:
    out = dict(n_ep=0, n_ep_ok=0, n_ep_bulge=0, ep_bulge_max=0.0)
    for seg in split_epochs(t):
        f = fold_metric(t[seg], m[seg], P_day, nb=nb)
        if f is None:
            continue
        out["n_ep"] += 1
        out["n_ep_ok"] += 1
        if np.isfinite(f["bulge_snr"]) and f["bulge_snr"] >= 2.0 and f["bulge"] > 0:
            out["n_ep_bulge"] += 1
            out["ep_bulge_max"] = max(out["ep_bulge_max"], f["bulge_snr"])
    return out


# ---------------------------------------------------------------- scan
ROW_COLS = ["key", "gid", "best_stamp", "best_star_id", "grade", "best_band",
            "best_P", "best_amp", "amp_snr", "best_zmag", "best_leak",
            "arc_len", "faint_frac", "shoulder", "bulge", "sag", "bulge_frac",
            "bulge_snr", "bump_prom", "bump_snr", "n_min", "sep", "d2_d1", "R21", "R31",
            "n_ep_bulge", "n_ep_ok", "score", "like_rmse", "kind"]


def _one(job):
    r, P_min, p2, template = job
    path = cache_path(r["best_stamp"], r["best_star_id"])
    got = load_lc(path)
    if got is None:
        return None
    t, m = got
    P = float(P_min) / 1440.0
    if not np.isfinite(P) or P <= 0:
        return None
    f = fold_metric(t, m, P, return_curve=template is not None)
    if f is None:
        return None
    ep = epoch_metric(t, m, P)
    f2 = fold_metric(t, m, 2 * P) if p2 else None

    # 深极小分桶（不受暗端噪声起伏影响）；_fold_feats 只留 R21/R31 作参考
    from _fold_feats import _fold_feats
    base = _fold_feats(t, m, P) or {}
    n_min = int(f["n_min_deep"])
    sep = float(f["sep_deep"])
    d2_d1 = float(f["d2_d1_deep"])
    ecl = bool(n_min >= 2 and np.isfinite(sep) and 0.3 <= sep <= 0.7
               and f["d2_deep"] > 0.02 * max(f["amp_cycle"], 1e-9) and d2_d1 >= 0.12)

    shoulder = f["shoulder"]
    sig = f["bulge_snr"]
    sh = min(max(shoulder, 0.0), 1.0) if np.isfinite(shoulder) else 0.0
    ok = (f["bulge"] > 0 and f["bulge"] >= f["sag"]
          and f["cov"] >= 0.85 and 0.3 <= f["arc_len"] <= 0.9
          and np.isfinite(sig) and sig >= 3.0)
    sc = sh * min(max(sig, 0.0) / 5.0, 1.0) if ok else 0.0
    if ecl:
        kind = "ecl"
    elif n_min >= 2:
        kind = "multi"          # 双极小但不是 0.5 相隔的食：另桶，不混进脉动体
    elif np.isfinite(f["bump_snr"]) and f["bump_snr"] >= 5 and f["bump_prom"] > 0.02:
        kind = "bump"
    else:
        kind = "shoulder"

    out = dict(r)
    out.update({k: f[k] for k in (
        "arc_len", "curv_ratio", "shoulder", "s_start", "s_mid", "s_end",
        "bulge", "sag", "bulge_frac", "bulge_snr", "bump_prom", "bump_snr",
        "bump_x", "cov", "n_bins_valid", "phase_max", "phase_min", "amp_arc",
        "amp_cycle", "faint_frac")})
    out.update(ep)
    out.update(n_min=n_min, sep=sep, d2_d1=d2_d1,
               d1_deep=f["d1_deep"], d2_deep=f["d2_deep"],
               n_pts=len(t),
               n_min_fs=int(base.get("n_min", 0)),
               R21=base.get("R21", np.nan), R31=base.get("R31", np.nan))
    out["score"] = float(sc)
    out["kind"] = kind
    if template is not None:
        nc = norm_curve(f["curve"])
        out["like_rmse"] = (float(np.sqrt(np.mean((nc - template) ** 2)))
                            if nc is not None else np.nan)
    if f2 is not None:
        out["bulge_2P"] = f2["bulge"]
        out["bulge_snr_2P"] = f2["bulge_snr"]
        out["shoulder_2P"] = f2["shoulder"]
    return out


def cmd_scan(args) -> int:
    q = pd.read_parquet(args.quality, columns=[
        "key", "gid", "best_stamp", "best_star_id", "grade", "best_band",
        "best_P", "best_amp", "amp_snr", "best_zmag", "best_leak"])
    grades = [g.strip().upper() for g in args.grade.split(",") if g.strip()]
    q = q[q.grade.isin(grades)]
    q = q[q.best_P.notna() & (q.best_P >= args.pmin) & (q.best_P < args.pmax)]
    if args.amp_min > 0:
        q = q[q.best_amp >= args.amp_min]
    if args.snr_min > 0:
        q = q[q.amp_snr >= args.snr_min]
    if args.no_leaky:
        q = q[q.best_leak != "DOMINATED"]
    q = q.reset_index(drop=True)
    if args.limit and len(q) > args.limit:
        q = q.sample(n=args.limit, random_state=args.seed).reset_index(drop=True)

    have = {p.name for p in CACHE.glob("*_z.npz")}
    q["_fn"] = (q.best_stamp.astype(str) + "_"
                + q.best_star_id.astype("int64").astype(str) + "_z.npz")
    miss = int((~q._fn.isin(have)).sum())
    q = q[q._fn.isin(have)]
    if not len(q):
        print("没有可扫的星（缓存全缺）")
        return 2
    print(f"待扫 {len(q)} 颗（缺缓存跳过 {miss}）  workers={args.workers}", flush=True)

    template = None
    template_arc = None
    if args.like:
        allq = pd.read_parquet(args.quality, columns=[
            "key", "best_stamp", "best_star_id", "best_P"])
        er = allq[allq.key == args.like]
        if not len(er):
            print(f"--like {args.like} 不在 {args.quality}")
            return 2
        er = er.iloc[0]
        eg = load_lc(cache_path(er.best_stamp, er.best_star_id))
        if eg is None:
            print(f"--like {args.like} 没有缓存光变")
            return 2
        ef = fold_metric(eg[0], eg[1], float(er.best_P) / 1440.0, return_curve=True)
        template = norm_curve(ef["curve"]) if ef else None
        template_arc = float(ef["arc_len"]) if ef else None
        if template is None:
            print("模板曲线归一化失败")
            return 2
        print(f"模板 {args.like}（{er.best_stamp}|{int(er.best_star_id)}，"
              f"P={float(er.best_P):.3f} min）：按下降弧形状排序", flush=True)

    jobs = [(r._asdict(), r.best_P, args.two_p, template) for r in q.itertuples(index=False)]
    rows, done, t0 = [], 0, time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_one, j) for j in jobs]
        for fu in as_completed(futs):
            done += 1
            v = fu.result()
            if v:
                rows.append(v)
            if done % 5000 == 0:
                print(f"  [{done}/{len(jobs)}] {len(rows)} 条", flush=True)

    d = pd.DataFrame(rows)
    outdir = Path(args.out or DEFAULT_OUT)
    outdir.mkdir(parents=True, exist_ok=True)
    tag = "_".join(grades)
    pq = outdir / f"decline_{tag}.parquet"
    d.to_parquet(pq, index=False)
    cols = [c for c in ROW_COLS if c in d.columns]
    dt = time.time() - t0
    print(f"\n完成 {len(rows)}/{len(jobs)} 颗，{dt:.1f} s "
          f"({1000 * dt / max(len(jobs), 1):.1f} ms/颗) -> {pq}", flush=True)
    if "kind" in d.columns:
        print("分桶：" + d.kind.value_counts().to_dict().__str__(), flush=True)
    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]
    tt = d[d.kind.isin(kinds)] if kinds and "kind" in d.columns else d
    if template is not None and "like_rmse" in d.columns:
        dd = d[np.isfinite(d.like_rmse)
               & (np.abs(d.arc_len - template_arc) <= 0.2)]
        top = dd.sort_values("like_rmse").head(args.top)
    else:
        top = tt.sort_values(["score", "bulge_snr"], ascending=False).head(args.top)
    top.to_csv(outdir / f"top_{tag}.csv", index=False, encoding="utf-8-sig")
    print(f"top {len(top)}（kind={kinds}） -> {outdir / f'top_{tag}.csv'}\n", flush=True)
    print_rows(top[cols].to_dict("records"), cols)
    return 0


def cmd_list(args) -> int:
    d = pd.read_parquet(args.parquet)
    if args.kind:
        kinds = [k.strip() for k in args.kind.split(",") if k.strip()]
        d = d[d.kind.isin(kinds)]
    if args.pmin is not None:
        d = d[d.best_P >= args.pmin]
    if args.pmax is not None:
        d = d[d.best_P <= args.pmax]
    if args.amp_min is not None:
        d = d[d.best_amp >= args.amp_min]
    if args.amp_max is not None:
        d = d[d.best_amp <= args.amp_max]
    if args.zmax is not None:
        d = d[d.best_zmag <= args.zmax]
    if args.clean:
        d = d[d.best_leak.eq("CLEAN")]
    if args.min_shoulder is not None:
        d = d[d.shoulder >= args.min_shoulder]
    if args.min_snr is not None:
        d = d[d.bulge_snr >= args.min_snr]
    if args.nmin_max is not None and "n_min" in d.columns:
        d = d[d.n_min <= args.nmin_max]
    if args.faint_min is not None and "faint_frac" in d.columns:
        d = d[d.faint_frac >= args.faint_min]
    if args.arc_min is not None:
        d = d[d.arc_len >= args.arc_min]
    d = d.sort_values(args.sort, ascending=args.asc).head(args.limit)
    cols = [c for c in ROW_COLS if c in d.columns]
    print_rows(d[cols].to_dict("records"), cols)
    if args.csv:
        d.to_csv(args.csv, index=False, encoding="utf-8-sig")
        print(f"\n{len(d)} 行 -> {args.csv}")
    return 0


def cmd_sheet(args) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = pd.read_parquet(args.parquet) if args.parquet.endswith(".parquet") \
        else pd.read_csv(args.parquet)
    if args.kind:
        d = d[d.kind == args.kind]
    d = d.sort_values(args.sort, ascending=args.asc).head(args.limit)
    n = len(d)
    ncol = args.ncol
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.5 * nrow))
    axes = np.atleast_1d(axes).ravel()
    made = 0
    for ax, (_, r) in zip(axes, d.iterrows()):
        got = load_lc(cache_path(r.best_stamp, int(r.best_star_id)))
        if got is None:
            ax.axis("off")
            continue
        t, m = got
        f = fold_metric(t, m, float(r.best_P) / 1440.0, return_curve=True)
        if f is None:
            ax.axis("off")
            continue
        c = f["curve"]
        ph0 = f["phase_max"]
        ps = (c["ph"] - ph0) % 1.0
        for off in (-1, 0):
            ax.plot(ps + off, m, ".", ms=0.8, alpha=0.18, color="0.45")
        pa = np.arange(len(c["x"])) / NB
        for off in (-1, 0):
            ax.plot(pa + off, c["mag"], "-", color="crimson", lw=1.2)
        lo, hi = np.percentile(m, [1, 99])
        pad = max((hi - lo) * 0.15, 0.02)
        ax.set_ylim(hi + pad, lo - pad)
        ax.set_xlim(-1, 1)
        ax.set_title(f"{r.key}  P={float(r.best_P)/1440:.3f}d  "
                     f"amp={float(r.best_amp):.2f}  z={float(r.best_zmag):.1f}  "
                     f"sh={float(r.shoulder):+.2f}", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.25, lw=0.3)
        made += 1
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(f"{args.title or Path(args.parquet).stem}  N={made}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi)
    plt.close(fig)
    print(f"{made} 张 -> {out}")
    return 0


def cmd_top(args) -> int:
    d = pd.read_parquet(args.parquet)
    if args.kind:
        d = d[d.kind == args.kind]
    if args.min_snr:
        d = d[d.score >= args.min_snr]
    if args.by == "like_rmse" and "like_rmse" in d.columns:
        d = d[np.isfinite(d.like_rmse)].sort_values("like_rmse").head(args.limit)
    else:
        d = d.sort_values(["score", "bulge_snr"], ascending=False).head(args.limit)
    cols = [c for c in ROW_COLS if c in d.columns]
    print_rows(d[cols].to_dict("records"), cols)
    if args.csv:
        d.to_csv(args.csv, index=False, encoding="utf-8-sig")
        print(f"\n-> {args.csv}")
    return 0


# ---------------------------------------------------------------- show
def _period_from_quality(stamp: str, star: int) -> float | None:
    if not QUALITY.is_file():
        return None
    d = pd.read_parquet(QUALITY, columns=["best_stamp", "best_star_id", "best_P"])
    r = d[(d.best_stamp == stamp) & (d.best_star_id == int(star))]
    return float(r.best_P.iloc[0]) if len(r) else None


def _show_png(t, m, P, f, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8))
    td = t
    lo, hi = np.percentile(m, [1, 99])
    pad = max((hi - lo) * 0.15, 0.02)

    ax[0].plot(td, m, ".", ms=1.2, alpha=0.4, color="0.3")
    ax[0].set_ylim(hi + pad, lo - pad)
    ax[0].set_title(f"raw  N={len(t)}")
    ax[0].set_xlabel("days")

    c = f["curve"]
    ph0 = f["phase_max"]
    ps = (c["ph"] - ph0) % 1.0          # 0..1，最亮在 0
    for off in (-1, 0):
        ax[1].plot(ps + off, m, ".", ms=1.0, alpha=0.22, color="0.5")
    pa = np.arange(len(c["x"])) / NB    # 0 在下降起点，连续不回绕
    for off in (-1, 0):
        ax[1].plot(pa + off, c["mag"], "-o", ms=3, color="crimson", lw=1.6)
        ax[1].plot(pa + off, c["chord"], "--", color="0.2", lw=1.0)
    ax[1].set_xlim(-1, 1)
    ax[1].set_ylim(hi + pad, lo - pad)
    ax[1].set_title(f"fold  P={P*1440:.3f} min  bulge={f['bulge']:.3f}")
    ax[1].set_xlabel("phase (max at 0)")

    ax[2].plot(c["x"], c["slope"], "-o", ms=3, color="tab:blue")
    ax[2].axhline(np.median(c["slope"]), color="0.4", ls=":")
    ax[2].set_title(f"slope on decline  shoulder={f['shoulder']:+.2f}")
    ax[2].set_xlabel("decline x")

    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def cmd_show(args) -> int:
    stamp, star = args.stamp, int(args.star)
    p = cache_path(stamp, star)
    if not p.exists():
        print(f"缺缓存 {p}（先用 scripts/westlake.py 或出图链取数）")
        return 2
    got = load_lc(p)
    if got is None:
        print("读不出来")
        return 2
    t, m = got
    P_min = args.period or _period_from_quality(stamp, star)
    if not P_min:
        print("没有周期，用 --period 指定（分钟）")
        return 2
    P = float(P_min) / 1440.0
    f = fold_metric(t, m, P, return_curve=True)
    if f is None:
        print("有效箱不足或弧长异常")
        return 2
    ep = epoch_metric(t, m, P)
    f2 = fold_metric(t, m, 2 * P)
    print(f"{stamp}|{star}  P={P_min:.5f} min = {P*1440/1440:.5f} d  N={len(t)}")
    print(f"  最亮 phi={f['phase_max']:.3f}  最暗 phi={f['phase_min']:.3f}  "
          f"下降弧长 {f['arc_len']:.2f} 周期  落差 {f['amp_arc']:.3f} mag")
    print(f"  bulge {f['bulge']:+.3f} mag ({f['bulge_snr']:.1f}sigma)  "
          f"bulge/amp {f['bulge_frac']:.2f}  sag {f['sag']:.3f}")
    print(f"  shoulder {f['shoulder']:+.2f}  (slope start {f['s_start']:.2f} / "
          f"mid {f['s_mid']:.2f} / end {f['s_end']:.2f})  "
          f"faint_frac {f['faint_frac']:.2f}")
    print(f"  strict bump {f['bump_prom']:.3f} mag ({f['bump_snr']:.1f}sigma) @ x={f['bump_x']}")
    print(f"  有效箱 {f['n_bins_valid']}/{NB}  下降弧覆盖 {f['cov']*100:.0f}%  "
          f"sigma={f['sigma']:.4f}  sigma_bin={f['sigma_bin']:.4f}")
    print(f"  epoch: {ep['n_ep_ok']} 段可折，{ep['n_ep_bulge']} 段独立检出突起"
          f"（最大 {ep['ep_bulge_max']:.1f}sigma）")
    if f2:
        print(f"  2P: bulge {f2['bulge']:+.3f} mag ({f2['bulge_snr']:.1f}sigma)  "
              f"shoulder {f2['shoulder']:+.2f}")
    print(f"  深极小：n_min={f['n_min_deep']}  sep={f['sep_deep']:.2f}  "
          f"d2/d1={f['d2_d1_deep']:.2f}  (prom>{f['prom_thr']:.3f} mag)")
    try:
        from _fold_feats import _fold_feats
        b = _fold_feats(t, m, P) or {}
        print(f"  Fourier（参考）：R21={b.get('R21', float('nan')):.2f}  "
              f"R31={b.get('R31', float('nan')):.2f}")
    except Exception:                                        # noqa: BLE001
        pass
    c = f["curve"]
    print("\n  x    phase   mag    slope")
    for i in range(0, len(c["x"]), max(1, len(c["x"]) // 12)):
        print(f"  {c['x'][i]:.2f}  {c['phase'][i]:.3f}  {c['mag'][i]:.3f}  {c['slope'][i]:+.3f}")
    if args.png:
        out = Path(args.png)
        out.parent.mkdir(parents=True, exist_ok=True)
        _show_png(t, m, P, f, out)
        print(f"\n  -> {out}")
    if args.json:
        d = {k: v for k, v in f.items() if k != "curve"}
        d.update(ep)
        print(json.dumps(d, ensure_ascii=False, indent=1, default=str))
    return 0


# ---------------------------------------------------------------- cli
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="批量扫 A/B/... 级候选")
    s.add_argument("--quality", default=str(QUALITY))
    s.add_argument("--grade", default="A")
    s.add_argument("--pmin", type=float, default=6.0, help="周期下限（分钟）")
    s.add_argument("--pmax", type=float, default=2880.0, help="周期上限（分钟）")
    s.add_argument("--amp-min", type=float, default=0.05)
    s.add_argument("--snr-min", type=float, default=5.0)
    s.add_argument("--no-leaky", action="store_true", default=True)
    s.add_argument("--two-p", action="store_true", default=True)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--seed", type=int, default=20261206)
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--out", default=str(DEFAULT_OUT))
    s.add_argument("--top", type=int, default=30)
    s.add_argument("--kinds", default="shoulder,bump,ecl",
                   help="只对哪些桶出 top（parquet 里保留全部）")
    s.add_argument("--like", default=None,
                   help="模板 key（如 g46905299）：按下降弧归一化形状的 RMSE 排序")
    s.set_defaults(func=cmd_scan)

    s = sub.add_parser("top", help="看已扫结果的前 N")
    s.add_argument("parquet")
    s.add_argument("--limit", type=int, default=30)
    s.add_argument("--kind", default=None, choices=["bump", "shoulder", "ecl", "multi"])
    s.add_argument("--min-snr", type=float, default=0.0)
    s.add_argument("--by", default="score", choices=["score", "like_rmse"])
    s.add_argument("--csv", default=None)
    s.set_defaults(func=cmd_top)

    s = sub.add_parser("list", help="按质量/周期/振幅筛短名单")
    s.add_argument("parquet")
    s.add_argument("--kind", default="shoulder")
    s.add_argument("--pmin", type=float, default=None, help="分钟")
    s.add_argument("--pmax", type=float, default=None, help="分钟")
    s.add_argument("--amp-min", type=float, default=None)
    s.add_argument("--amp-max", type=float, default=None)
    s.add_argument("--zmax", type=float, default=None)
    s.add_argument("--clean", action="store_true")
    s.add_argument("--min-shoulder", type=float, default=None)
    s.add_argument("--min-snr", type=float, default=None)
    s.add_argument("--nmin-max", type=int, default=None)
    s.add_argument("--faint-min", type=float, default=None,
                   help="低于半深的相位占比下限（食双星 ~0.15，宽下降 ~0.4）")
    s.add_argument("--arc-min", type=float, default=None, help="下降弧长下限")
    s.add_argument("--sort", default="score")
    s.add_argument("--asc", action="store_true")
    s.add_argument("--limit", type=int, default=30)
    s.add_argument("--csv", default=None)
    s.set_defaults(func=cmd_list)

    s = sub.add_parser("sheet", help="缩略图总表（一颗一格）")
    s.add_argument("parquet")
    s.add_argument("--limit", type=int, default=24)
    s.add_argument("--ncol", type=int, default=4)
    s.add_argument("--kind", default=None)
    s.add_argument("--sort", default="score")
    s.add_argument("--asc", action="store_true")
    s.add_argument("--out", required=True)
    s.add_argument("--title", default=None)
    s.add_argument("--dpi", type=int, default=110)
    s.set_defaults(func=cmd_sheet)

    s = sub.add_parser("show", help="单颗诊断（打印 + 可选 png）")
    s.add_argument("stamp")
    s.add_argument("star", type=int)
    s.add_argument("--period", type=float, default=None, help="分钟")
    s.add_argument("--png", default=None)
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_show)

    a = ap.parse_args()
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
