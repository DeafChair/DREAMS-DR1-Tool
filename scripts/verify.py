#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""单目标核验：取数 → 定周期 → 相位相干 → 已知性检查 → 出图与报告。

用法::

    python scripts/verify.py D01.S28.0601 4304
    python scripts/verify.py D01.S28.0601 4304 --period 12.3456
    python scripts/verify.py D01.S28.0601 4304 --no-remote --out out/verify
    python scripts/verify.py D01.S28.0601 4304 --online

输出目录里会写入 ``verify.json``、``report.md`` 和 ``sixpanel_<stamp>_<star>.png``。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

KIT = Path(__file__).absolute().parent
ROOT = KIT.parent
sys.path.insert(0, str(ROOT))


def _period_from_ls(t, mag, emag, pmin, pmax, oversample):
    from dreams import prewhiten as PW
    fmin = 1.0 / (pmax * 60.0)
    fmax = 1.0 / (pmin * 60.0)
    peaks, _resid = PW.prewhiten(t, mag, emag, fmin, fmax, n_iter=1,
                                 oversample=oversample)
    if not peaks:
        return None
    p = max(peaks, key=lambda x: x.get("power", 0.0))
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="DREAMS DR1 单目标核验")
    ap.add_argument("stamp")
    ap.add_argument("star", type=int)
    ap.add_argument("--band", default="z")
    ap.add_argument("--period", type=float, help="周期（分钟）；不给则自动做 LS 搜索")
    ap.add_argument("--pmin", type=float, default=5.0, help="搜索最短周期（分钟）")
    ap.add_argument("--pmax", type=float, default=1440.0, help="搜索最长周期（分钟）")
    ap.add_argument("--oversample", type=float, default=5.0)
    ap.add_argument("--online", action="store_true", help="联网查 VizieR/SIMBAD/ZTF")
    ap.add_argument("--no-ps1", action="store_true", help="不获取 PS1 彩色 cutout")
    ap.add_argument("--no-remote", action="store_true", help="只用本地缓存/h5，不联网取数")
    ap.add_argument("--out", default=None)
    ap.add_argument("--lang", default="zh", choices=["zh", "en"])
    ap.add_argument("--dpi", type=int, default=150)
    args = ap.parse_args(argv)

    from dreams import config as CFG
    from dreams import contracts as K
    from dreams import epoch as E
    from dreams import fig6 as F6
    from dreams import knowncat as KC
    from dreams.fig import block_for_star

    outdir = Path(args.out) if args.out else CFG.FIG_DIR / "verify" / f"{args.stamp}_{args.star}"
    outdir.mkdir(parents=True, exist_ok=True)

    block, idx = block_for_star(args.stamp, args.star, band=args.band,
                                allow_remote=not args.no_remote)
    if block is None:
        raise SystemExit(f"无法读取 {args.stamp}|{args.star}（缓存/本地 h5/远程均不可用）")
    lc = block.lightcurve(idx, mode="ls")
    if lc is None or len(lc["t"]) < 20:
        raise SystemExit(f"有效点太少: {0 if lc is None else len(lc['t'])}")
    t = np.asarray(lc["t"], float)
    mag = np.asarray(lc["mag"], float)
    emag = np.asarray(lc["emag"], float)

    # 光行时改正后的 MJD（用于出图；差异只影响绝对相位，不影响周期）
    t_mjd = float(np.nanmin(block.mjd)) + t / 86400.0
    ra = float(block.ra[idx]) if np.isfinite(block.ra[idx]) else float("nan")
    dec = float(block.dec[idx]) if np.isfinite(block.dec[idx]) else float("nan")
    zmag = float(np.nanmedian(mag))

    result = dict(stamp=args.stamp, star_id=int(args.star), band=args.band,
                  ra=ra, dec=dec, n_points=int(len(t)), zmag=zmag)
    if args.period:
        p_min = float(args.period)
        p_info = dict(P_min=p_min, source="user")
    else:
        peak = _period_from_ls(t, mag, emag, args.pmin, args.pmax, args.oversample)
        if peak is None:
            raise SystemExit("没有搜索到周期，请用 --period 指定")
        p_min = float(peak["P_min"])
        p_info = dict(P_min=p_min, source="ls", power=float(peak.get("power", 0.0)),
                      fap=float(peak.get("fap", float("nan"))),
                      amp_mmag=float(peak.get("amp_mmag", float("nan"))))
    result["period"] = p_info

    coh = E.epoch_consistency(t, mag, p_min)
    result["epoch_consistency"] = {
        k: (float(v) if isinstance(v, (np.floating, float)) else v)
        for k, v in coh.items()
    }

    known_rows, gaia, ztf = KC.check_all(ra, dec, do_network=bool(args.online), quiet=True)
    result["known"] = known_rows
    result["gaia"] = gaia
    result["ztf"] = ztf

    ps1_png = None
    if not args.no_ps1 and np.isfinite(ra) and np.isfinite(dec):
        ps1_path = outdir / f"ps1_{args.stamp}_{args.star}.png"
        ps1 = KC.ps1_cutout(ra, dec, ps1_path, size=80, timeout=120)
        result["ps1"] = ps1
        if ps1.get("status") == "OK":
            ps1_png = str(ps1_path)
        else:
            print(f"PS1 cutout 获取失败: {ps1.get('note', '')}", file=sys.stderr)

    png = outdir / f"sixpanel_{args.stamp}_{args.star}.png"
    fig, _metrics = F6.sixpanel(
        str(png), t_mjd, mag, p_min, 0.0, ra, dec, zmag,
        ps1_png=ps1_png, lang=args.lang,
        coh=float(coh.get("coh", float("nan"))),
        dpi=args.dpi, emag=emag,
    )
    result["figure"] = str(png)

    (outdir / "verify.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    lines = [
        f"# 核验: {args.stamp} | {args.star}",
        "",
        f"- 坐标: RA={ra:.6f}, Dec={dec:.6f}",
        f"- 有效点数: {len(t)}",
        f"- z 中位星等: {zmag:.3f}",
        f"- 周期: {p_min:.6f} min ({p_min * K.DAYS_PER_MIN:.6f} d), 来源: {p_info.get('source')}",
        f"- 相位相干: coh={coh.get('coh')} verdict={coh.get('verdict')}",
        f"- 六联图: {png.name}",
        "",
        "## 已知性",
        "",
        "| table | status | note |",
        "|---|---|---|",
    ]
    for r in known_rows:
        lines.append(f"| {r.get('table', '')} | {r.get('status', '')} | {str(r.get('note', ''))[:120]} |")
    (outdir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"输出目录: {outdir}")
    print(f"P={p_min:.6f} min ({p_min * K.DAYS_PER_MIN:.6f} d)  coh={coh.get('coh')}  verdict={coh.get('verdict')}")
    print(f"六联图: {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
