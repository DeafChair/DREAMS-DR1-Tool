# -*- coding: utf-8 -*-
"""已知性统一入口：这颗星在本地/在线星表里到底有没有登记（六态，不把 ERR 当“无”）。

  · `query_position.py`  —— 坐标 → 29 张表全查
  · `vizier_varcats.py`  —— 哈佛镜像定向查变星目录
  · `simbad_coo.py`      —— SIMBAD 锥形
外加 Gaia DR4 本地 1.7M 表。

用法：

六态（与 `dreams/knowncat.py` 一致）：
    HIT    表里有记录（给最近角距/名称）
    NONE   表覆盖该天区，但 R 内没有
    NOCOV  表不覆盖这个 dec
    ERR    查询失败 —— **绝不当作“无”**，单目标模式退出码 1
"""
from __future__ import annotations

import argparse
import csv
import os
import re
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

from _common import emit  # noqa: E402
from dreams import config as CFG  # noqa: E402

DB = Path(os.environ.get("DREAMS_DB", str(CFG.ROOT / "candidates.db")))
_gaia_env = os.environ.get("DREAMS_GAIA_FLAGS", "").strip()
GAIA_FLAGS = Path(_gaia_env).expanduser() if _gaia_env else None


def connect() -> sqlite3.Connection:
    if not DB.is_file():
        raise FileNotFoundError(f"未找到候选库: {DB}")
    uri = "file:%s?mode=ro" % str(DB).replace("\\", "/")
    con = sqlite3.connect(uri, uri=True, timeout=10)
    con.row_factory = sqlite3.Row
    return con


def db_target(key=None, name=None, stamp=None, star=None) -> dict:
    where, params = [], []
    if key:
        where.append("key=?"); params.append(key)
    if name:
        where.append("name=?"); params.append(name)
    if stamp:
        where.append("stamp=?"); params.append(stamp)
    if star is not None:
        where.append("star_id=?"); params.append(int(star))
    if not where:
        return {}
    if not DB.is_file():
        return {}
    con = connect()
    r = con.execute("select key,name,ra,dec,stamp,star_id,global_id from candidates "
                    "where " + " and ".join(where) + " limit 1", params).fetchone()
    return dict(r) if r else {}


def sex2deg(s: str, hours: bool) -> float:
    t = s.strip().replace(":", " ").replace(",", " ")
    neg = t.startswith("-")
    t = t.lstrip("+-")
    parts = t.split()
    if len(parts) == 1:
        tok = parts[0]
        if len(tok) >= 6 and tok.isdigit():
            parts = [tok[:2], tok[2:4], tok[4:]]
        else:
            v = float(tok)
            return -v if neg else v
    if len(parts) == 2:
        a, b = float(parts[0]), float(parts[1])
        v = a + b / 60.0
    elif len(parts) == 3:
        a, b, c = (float(x) for x in parts)
        v = a + b / 60.0 + c / 3600.0
    else:
        raise SystemExit(f"看不懂的坐标: {s!r}")
    if hours:
        v *= 15.0
    return -v if neg else v


def parse_coord(text: str) -> tuple[float, float]:
    t = text.replace(",", " ").split()
    if len(t) == 2:
        return float(t[0]), float(t[1])
    if len(t) == 6:
        return sex2deg(" ".join(t[:3]), True), sex2deg(" ".join(t[3:]), False)
    if len(t) == 4:
        return sex2deg(" ".join(t[:2]), True), sex2deg(" ".join(t[2:]), False)
    raise SystemExit("坐标要 6 段（h m s d m s）或 2 个数（十进制度）")


_GAIA = None
GAIA_COLS = ["key", "gid", "grade", "ra", "dec", "n_gaia_1as", "n_var_1as",
             "n_possible_1as", "nearest_sep_as", "nearest_flag", "gaia_known",
             "gaia_possible_only", "gaia_none", "unknown_pure"]


def load_gaia():
    global _GAIA
    if _GAIA is None:
        import pyarrow.parquet as pq
        _GAIA = pq.read_table(GAIA_FLAGS, columns=GAIA_COLS).to_pandas()
    return _GAIA


def gaia_row(gid, ra=None, dec=None, radius=5.0) -> dict | None:
    if GAIA_FLAGS is None or not GAIA_FLAGS.exists():
        return None
    try:
        import math
        import numpy as np
        df = load_gaia()
        if gid is not None:
            sub = df[df["gid"] == int(gid)]
            return sub.iloc[0].to_dict() if len(sub) else None
        if ra is None:
            return None
        dra = np.abs((df["ra"].to_numpy() - ra + 180) % 360 - 180)
        m = (dra <= radius / 3600.0) & (np.abs(df["dec"].to_numpy() - dec) <= radius / 3600.0)
        sub = df[m]
        if sub.empty:
            return None
        rr = np.radians(sub["ra"].to_numpy())
        dd = np.radians(sub["dec"].to_numpy())
        c1 = math.sin(math.radians(dec)) * np.sin(dd)
        c2 = math.cos(math.radians(dec)) * np.cos(dd) * np.cos(rr - math.radians(ra))
        sep = np.degrees(np.arccos(np.clip(c1 + c2, -1, 1))) * 3600.0
        sub = sub.assign(sep_as=sep)
        sub = sub[sub["sep_as"] <= radius].sort_values("sep_as")
        return sub.iloc[0].to_dict() if len(sub) else None
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def run_check(ra: float, dec: float, online: bool, gid=None) -> list[dict]:
    from dreams import knowncat
    rows, _g, _p = knowncat.check_all(ra, dec, radii=(5, 10, 30),
                                      do_network=online, quiet=True)
    for r in rows:
        if r.get("note") == "--no-network":
            r["status"] = "SKIP"
    g = gaia_row(gid, ra, dec, radius=5.0)
    if g and "error" not in g:
        if g.get("n_var_1as", 0) > 0:
            status, note = "HIT", f"{g['n_var_1as']} 个 VARIABLE 在 1″ 内"
        elif g.get("gaia_none"):
            status, note = "NONE", "1″ 内没有 Gaia 源"
        else:
            status, note = "NONE", f"最近 {g.get('nearest_sep_as', 0):.2f}″ / " \
                                   f"{g.get('nearest_flag')}"
        rows.append({"table": "GaiaDR4(本地)", "status": status,
                     "nearest_arcsec": g.get("nearest_sep_as"),
                     "nearest_name": g.get("key"), "note": note,
                     "radii": {"5": g.get("n_var_1as", 0)},
                     "grade": g.get("grade"),
                     "unknown_pure": g.get("unknown_pure")})
    elif g and "error" in g:
        rows.append({"table": "GaiaDR4(本地)", "status": "ERR",
                     "note": g["error"], "radii": {}})
    elif gid is not None:
        rows.append({"table": "GaiaDR4(本地)", "status": "NOCOV",
                     "note": "不在 ABCDK 1.7M 表内", "radii": {}})
    return rows


COLS = ["table", "status", "nearest_arcsec", "nearest_name",
        "nearest_period", "nearest_type", "note"]


def cmd_check(args) -> int:
    key = name = stamp = None
    star = None
    if args.targets:
        if len(args.targets) == 1:
            t = args.targets[0]
            if t.startswith("g") and t[1:].isdigit():
                key = t
            elif "|" in t:
                name = t
            else:
                name = t
        elif len(args.targets) == 2:
            stamp, star = args.targets[0], int(args.targets[1])
            name = f"{stamp}|{star}"
    ra, dec = args.ra, args.dec
    rec = db_target(key, name, stamp, star)
    if rec:
        ra = rec["ra"] if ra is None else ra
        dec = rec["dec"] if dec is None else dec
        key = key or rec["key"]
    if (ra is None or dec is None) and stamp and star is not None:
        try:
            from dreams.fig import block_for_star
            b, k = block_for_star(stamp, star)
            if b is not None:
                ra, dec = float(b.ra[k]), float(b.dec[k])
        except Exception as exc:  # noqa: BLE001
            print(f"读取 {stamp}|{star} 坐标失败: {type(exc).__name__}: {exc}", file=sys.stderr)
    if ra is None or dec is None:
        raise SystemExit("需要 stamp star / --ra --dec")
    gid = rec.get("global_id") if rec else None
    rows = run_check(ra, dec, args.online, gid)

    if args.json or args.csv:
        emit(rows, COLS, args.json, args.csv)
    else:
        show = rows if args.all else [r for r in rows if r.get("status") != "SKIP"]
        print("=" * 64)
        print(f"已知性  {name or key or ''}   ra={ra:.6f} dec={dec:.6f}"
              f"   {'在线' if args.online else '本地'}")
        print("=" * 64)
        emit(show, COLS)
        hits = [r for r in rows if r.get("status") == "HIT"]
        errs = [r for r in rows if r.get("status") == "ERR"]
        print(f"\n命中 {len(hits)} 张表 / ERR {len(errs)} 张")
        grow = next((r for r in rows if r.get("table") == "GaiaDR4(本地)"), None)
        if grow:
            print(f"Gaia DR4: status={grow.get('status')} "
                  f"grade={grow.get('grade', '-')} "
                  f"unknown_pure={grow.get('unknown_pure', '-')}")
    return 1 if any(r.get("status") == "ERR" for r in rows) else 0


def cmd_cone(args) -> int:
    coord = " ".join(args.coord)
    ra, dec = parse_coord(coord)
    from dreams import vizcone
    out = vizcone.run(ra, dec, radius=args.radius,
                      outdir=Path(args.out) if args.out else None)
    print(f"输出: {out['outdir']}  命中: {len(out['hits'])}")
    return 0


def cmd_batch(args) -> int:
    src = Path(args.input)
    rows = list(csv.DictReader(open(src, encoding="utf-8-sig")))
    if not rows:
        raise SystemExit("输入为空")
    out = []
    for i, r in enumerate(rows, 1):
        key = (r.get("key") or "").strip() or None
        stamp = (r.get("stamp") or "").strip() or None
        star = (r.get("star_id") or r.get("star") or "").strip() or None
        ra = float(r["ra"]) if r.get("ra") else None
        dec = float(r["dec"]) if r.get("dec") else None
        rec = db_target(key, None, stamp, star) if (key or stamp) else {}
        if rec:
            ra, dec = rec["ra"], rec["dec"]
            key = key or rec["key"]
            name = rec["name"]
            gid = rec.get("global_id")
        else:
            name = key or ""
            gid = None
        if ra is None or dec is None:
            out.append({"key": key, "name": name, "ra": "", "dec": "",
                        "gaia_grade": "", "gaia_known": "", "n_var_1as": "",
                        "hit5": "", "hit10": "", "err": "NO_COORD"})
            continue
        kr = run_check(ra, dec, args.online, gid)
        g = gaia_row(gid, ra, dec, 5.0) or {}
        hit5 = sum(1 for x in kr if (x.get("radii") or {}).get("5", 0) > 0)
        hit10 = sum(1 for x in kr if (x.get("radii") or {}).get("10", 0) > 0)
        err = sum(1 for x in kr if x.get("status") == "ERR")
        out.append({"key": key or "", "name": name, "ra": round(ra, 6),
                    "dec": round(dec, 6), "gaia_grade": g.get("grade", ""),
                    "gaia_known": g.get("gaia_known", ""),
                    "n_var_1as": g.get("n_var_1as", ""),
                    "hit5": hit5, "hit10": hit10, "err": err})
        if args.progress and i % 20 == 0:
            print(f"  ... {i}/{len(rows)}", file=sys.stderr)
    cols = list(out[0].keys())
    if args.out:
        with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, cols)
            w.writeheader()
            w.writerows(out)
        print(f"写出 {args.out}  {len(out)} 行")
    else:
        emit(out, cols, args.json, False)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="已知性统一入口（本地优先，ERR 不当无）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="单目标：本地星表 + Gaia DR4")
    c.add_argument("targets", nargs="*")
    c.add_argument("--ra", type=float)
    c.add_argument("--dec", type=float)
    c.add_argument("--online", action="store_true", help="补查 VizieR 在线")
    c.add_argument("--all", action="store_true", help="显示跳过的表")
    c.add_argument("--json", action="store_true")
    c.add_argument("--csv", action="store_true")

    c2 = sub.add_parser("cone", help="坐标 → VizieR 变星/身份星表全查")
    c2.add_argument("coord", nargs="+")
    c2.add_argument("--radius", type=float, default=60.0)
    c2.add_argument("--out")

    c3 = sub.add_parser("batch", help="CSV 批量 check")
    c3.add_argument("input")
    c3.add_argument("--out")
    c3.add_argument("--online", action="store_true")
    c3.add_argument("--json", action="store_true")
    c3.add_argument("--progress", action="store_true")

    args = ap.parse_args()
    if args.cmd == "check":
        return cmd_check(args)
    if args.cmd == "cone":
        return cmd_cone(args)
    return cmd_batch(args)


if __name__ == "__main__":
    raise SystemExit(main())
