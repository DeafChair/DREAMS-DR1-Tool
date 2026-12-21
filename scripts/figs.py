#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""单目标光变图：原始光变 + 相位折叠 P / 2P 三联图。

用法::

    python scripts/figs.py one D02.S7.0204 9148 --period 9.412745
    python scripts/figs.py one D02.S7.0204 9148 --period 9.412745 --band r --out out.png
    python scripts/figs.py one --ra 267.38 -29.59 --period 12.0

取数顺序：本地单星缓存 / 本地 h5 / 远程按需读取；默认输出到 DREAMS_FIG_DIR。
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

KIT = Path(__file__).absolute().parent
ROOT = KIT.parent
sys.path.insert(0, str(ROOT))


def period_from_db(stamp: str, star: int) -> float | None:
    """可选：从 DREAMS_DB 指定的候选库读取周期（分钟）。"""
    db = Path(os.environ.get("DREAMS_DB", str(ROOT / "candidates.db")))
    if not db.is_file():
        return None
    try:
        act = "file:%s?mode=ro" % str(db).replace("\\", "/")
        con = sqlite3.connect(act, uri=True, timeout=10)
        r = con.execute("select best_period, P_min from candidates "
                        "where stamp=? and star_id=? limit 1",
                        (stamp, star)).fetchone()
        con.close()
        return r[0] or r[1] if r else None
    except Exception:                                          # noqa: BLE001
        return None


def cmd_one(args) -> int:
    from dreams import config as CFG
    from dreams.fig import figure_one
    P = args.period or (period_from_db(args.stamp, args.star)
                        if args.stamp and args.star is not None else None)
    if not P:
        raise SystemExit("未指定周期：请用 --period（分钟）")
    if args.stamp is None:
        raise SystemExit("需要 stamp 和 star（或使用 matplotlib 数据接口）")
    out = Path(args.out) if args.out else CFG.FIG_DIR / f"{args.stamp}_{args.star}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    p = figure_one(args.stamp, args.star, float(P), str(out), band=args.band,
                   extra=args.extra, dpi=args.dpi, allow_remote=not args.no_remote)
    print(f"P={float(P):.6f} min  ->  {p}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="单目标三联图")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("one", help="单目标三联图")
    c.add_argument("stamp", nargs="?")
    c.add_argument("star", nargs="?", type=int)
    c.add_argument("--period", type=float, help="周期（分钟）")
    c.add_argument("--band", default="z")
    c.add_argument("--out")
    c.add_argument("--extra", default="")
    c.add_argument("--dpi", type=int, default=110)
    c.add_argument("--no-remote", action="store_true", help="只用本地缓存")

    args = ap.parse_args()
    return cmd_one(args)


if __name__ == "__main__":
    raise SystemExit(main())
