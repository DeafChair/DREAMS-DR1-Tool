# -*- coding: utf-8 -*-
"""VizieR 坐标 1″ 内全部目录清单（镜像站用法）。

通过镜像站的 catalogue 元数据查询列出覆盖某坐标的全部星表：

    /viz-bin/votable?-c=RA DEC&-c.rs=R&-meta=ap&-out.max=0

``-out.max=0`` 只取目录元数据，不取表数据；``-out.max=1000`` 会拉取数据，
在部分镜像上容易超时。

用法::

    python scripts/vizier_list.py --ra 268.600915533 --dec -29.280087379
    python scripts/vizier_list.py "17 54 24.22 -29 16 48.3" --radius 1
    python scripts/vizier_list.py --ra 268.6009 --dec -29.2801 --var-only
    python scripts/vizier_list.py --ra ... --dec ... --json out.json

输入：坐标（十进制或 h m s d m s），半径默认 1″。
输出：表格 / ``--json`` / ``--csv``；每行一个覆盖该坐标的目录，``var=Y`` 是标题/
      表号命中变星/变源关键词的目录。只读网络查询，不写库。
"""
from __future__ import annotations

import argparse
import re
import sys
import time
import xml.etree.ElementTree as ET

import requests

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

from _common import emit  # noqa: E402

NS = {"v": "http://www.ivoa.net/xml/VOTable/v1.3"}
HOSTS = ("vizier.cfa.harvard.edu", "vizier.idia.ac.za")
UA = "Mozilla/5.0 (dreams-dr1-tool vizier_list)"

# 已知的变星/变源目录（表号前缀）。关键词只作补充，避免把 PS1/Tycho 这类
# 测光表误判成变星表。
VAR_IDS = {
    "B/vsx", "B/gcvs",
    "II/287", "II/337", "II/348", "II/366", "II/376",
    "I/358",
    "J/A+A/439/559", "J/A+A/443/143", "J/A+A/605/A100", "J/A+A/619/A51",
    "J/A+A/648/A44", "J/A+A/652/A120", "J/A+A/674/A22", "J/A+A/677/A137",
    "J/A+A/691/A242", "J/AJ/153/204", "J/AJ/163/157", "J/AN/334/860",
    "J/AcA/52/129", "J/AcA/61/1", "J/AcA/61/285", "J/AcA/63/21",
    "J/AcA/64/177", "J/AcA/66/405", "J/AcA/67/297", "J/AcA/68/315",
    "J/AcA/69/321", "J/AcA/70/101", "J/AcA/71/189", "J/AcA/74/1",
    "J/ApJ/628/411", "J/ApJ/651/197", "J/ApJ/944/88",
    "J/ApJS/255/1", "J/ApJS/260/46", "J/ApJS/261/33", "J/ApJS/264/20",
    "J/MNRAS/349/1059", "J/MNRAS/364/117", "J/MNRAS/429/385",
    "J/MNRAS/441/715", "J/MNRAS/453/2022", "J/MNRAS/487/5584",
    "J/MNRAS/509/2566",
}
VAR_WORDS = (
    "variable", "variability", "eclipsing", "pulsat", "periodic", "cepheid",
    "rr lyr", "mira", "lpv", "long-period", "agn", "qso", "quasar",
    "transient", "flare", "t tauri", "yso", "young stellar", "binary",
    "contact", "ellipsoidal", "rotation", "spotted", "dwarf nova",
    "cataclysmic", "symbiotic", "supernova", "nova", "blap", "sx phe",
    "delta scuti", "gamma dor", "roap", "sdB", "white dwarf", "pulsar",
)


def parse_coord(text: str) -> tuple[float, float]:
    t = text.replace(",", " ").split()
    if len(t) == 2:
        return float(t[0]), float(t[1])
    if len(t) == 4:
        h, m, d, dm = (float(x) for x in t)
        return (h + m / 60.0) * 15.0, d + dm / 60.0
    if len(t) == 6:
        h, m, s, d, dm, ds = (float(x) for x in t)
        sign = -1.0 if text.split()[3].startswith("-") else 1.0
        return (h + m / 60.0 + s / 3600.0) * 15.0, \
               sign * (abs(d) + dm / 60.0 + ds / 3600.0)
    raise SystemExit("坐标要 2 个数（度）或 4/6 段（h m [s] d m [s]）")


_VAR_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in VAR_WORDS) + r")\b", re.I)


def is_var(name: str, desc: str) -> bool:
    if any(name == v or name.startswith(v + "/") for v in VAR_IDS):
        return True
    # 必须按词边界匹配：否则 "agn" 会命中 Magnier/magnitudes，
    # 把 PS1、Tycho 这类测光表误判成变星表。
    return bool(_VAR_RE.search(desc))


def fetch(host: str, ra: float, dec: float, radius: float) -> tuple[bytes, float]:
    url = "https://" + host + "/viz-bin/votable"
    p = {
        "-c": "%.9f %.9f" % (ra, dec),
        "-c.rs": ("%g" % radius),
        "-c.u": "arcsec",
        "-meta": "ap",
        "-out.max": "0",          # ★ 关键：0=只取目录元数据；1000 会 504
    }
    t0 = time.time()
    r = requests.get(url, params=p, timeout=90,
                     headers={"User-Agent": UA})
    r.raise_for_status()
    return r.content, round(time.time() - t0, 1)


def parse(content: bytes) -> list[dict]:
    root = ET.fromstring(content)
    best: dict[str, dict] = {}
    for res in root.findall(".//v:RESOURCE", NS):
        name = res.attrib.get("name")
        if not name:
            continue
        desc_el = res.find("v:DESCRIPTION", NS)
        desc = (desc_el.text or "").strip() if desc_el is not None else ""
        tables = [t.attrib.get("name") for t in res.findall(".//v:TABLE", NS)]
        row = {"catalog": name, "description": desc,
               "tables": len(tables), "var": is_var(name, desc)}
        old = best.get(name)
        if old is None or len(desc) > len(old["description"]):
            best[name] = row
    return sorted(best.values(), key=lambda x: x["catalog"])


def main() -> int:
    ap = argparse.ArgumentParser(
        description="VizieR 坐标 1″ 内全部目录清单（镜像站 -meta=ap&-out.max=0）")
    ap.add_argument("coord", nargs="*", help="RA Dec（度，或 h m s d m s）")
    ap.add_argument("--ra", type=float)
    ap.add_argument("--dec", type=float)
    ap.add_argument("--radius", type=float, default=1.0, help="半径，角秒（默认 1）")
    ap.add_argument("--var-only", action="store_true", help="只列变星/变源相关目录")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--csv", action="store_true")
    a = ap.parse_args()

    if a.ra is not None and a.dec is not None:
        ra, dec = a.ra, a.dec
    elif a.coord:
        ra, dec = parse_coord(" ".join(a.coord))
    else:
        ap.error("需要 --ra/--dec 或坐标字符串")

    last = None
    for host in HOSTS:
        try:
            content, sec = fetch(host, ra, dec, a.radius)
            rows = parse(content)
            break
        except Exception as exc:                              # noqa: BLE001
            last = "%s: %s" % (type(exc).__name__, str(exc)[:120])
            rows = None
    if rows is None:
        print("ERR 全部镜像不可用：" + str(last), file=sys.stderr)
        return 1

    n_var = sum(1 for r in rows if r["var"])
    print("VizieR@%s  ra=%.6f dec=%.6f  radius=%g\"  %.1fs" %
          (host, ra, dec, a.radius, sec), file=sys.stderr)
    print("catalogs=%d  variable-like=%d" % (len(rows), n_var), file=sys.stderr)

    show = [r for r in rows if r["var"]] if a.var_only else rows
    cols = ["var", "catalog", "description"]
    emit(show, cols, a.json, a.csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
