# -*- coding: utf-8 -*-
"""西湖大学 DREAMS 门户取数（官方单星 JSON 接口）。

  https://astro.westlake.edu.cn/dreams/database/star_demo1/<global_id>/

一次请求返回该星**两个 stamp × 两个波段**的全部点（mjd/mag/merr/flux/ferr/flag），
比 NADC 的 HDF5 Range 快 5–8 倍，而且按 global_id 取，天然避开 star_id 混源错配。

用法
  python scripts/westlake.py fetch --gids 40911108,6985829 --out cache/westlake
  python scripts/westlake.py fetch --labels labels.parquet --out cache/westlake --workers 8
  python scripts/westlake.py stats --out cache/westlake

说明
  · 断点续跑：npz 存在且能读就跳过
  · 原子写：.tmp.npz → os.replace
  · 默认 workers ≤ 8，每请求之间 sleep（默认 0.05 s），429/5xx 指数退避
  · 失败要记账：返回码非 0，并写 errors.csv
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://astro.westlake.edu.cn/dreams/database/star_demo1/%d/"
UA = "dreams-dr1-tool/0.1"
DEFAULT_OUT = Path(os.environ.get("DREAMS_WESTLAKE_DIR",
                                  str(Path.cwd() / "cache" / "westlake")))

_lock = threading.Lock()
_last = [0.0]


def _pace(min_gap=0.05):
    """全局最小请求间隔，避免瞬时并发把人家打满。"""
    with _lock:
        dt = time.time() - _last[0]
        if dt < min_gap:
            time.sleep(min_gap - dt)
        _last[0] = time.time()


def _get(gid, retries=4, timeout=45):
    req = urllib.request.Request(BASE % int(gid), headers={"User-Agent": UA})
    for i in range(retries):
        _pace()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read()), ""
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and i < retries - 1:
                time.sleep(2 ** i + random.random())
                continue
            return None, f"HTTP {e.code}"
        except Exception as e:                               # noqa: BLE001
            if i < retries - 1:
                time.sleep(2 ** i + random.random())
                continue
            return None, f"{type(e).__name__}: {e}"
    return None, "retries"


def _pack(records):
    """按波段拆成定长数组，保留 flag 与 field，供以后换判据重算。"""
    out = {}
    for band in ("z", "r"):
        s = [x for x in records if x.get("band") == band]
        if not s:
            out[f"{band}_t"] = np.zeros(0, np.float64)
            out[f"{band}_m"] = np.zeros(0, np.float32)
            out[f"{band}_e"] = np.zeros(0, np.float32)
            out[f"{band}_f"] = np.zeros(0, np.float32)
            out[f"{band}_g"] = np.zeros(0, np.int8)
            out[f"{band}_i"] = np.zeros(0, np.int8)
            continue
        s.sort(key=lambda x: x["mjd"])
        out[f"{band}_t"] = np.array([x["mjd"] for x in s], np.float64)
        out[f"{band}_m"] = np.array([x["mag"] for x in s], np.float32)
        out[f"{band}_e"] = np.array([x.get("merr", np.nan) for x in s], np.float32)
        out[f"{band}_f"] = np.array([x.get("flux", np.nan) for x in s], np.float32)
        out[f"{band}_g"] = np.array([int(x.get("flag", 0)) for x in s], np.int8)
        out[f"{band}_i"] = np.array([0 if x.get("field") == "D01" else 1 for x in s], np.int8)
    return out


def _save(out_dir: Path, gid: int, arr):
    p = out_dir / f"{gid}.npz"
    tmp = out_dir / f"{gid}.tmp.npz"
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, gid=np.int64(gid),
                            fetched=np.array(time.strftime("%Y-%m-%d")), **arr)
    os.replace(tmp, p)
    return p


def _one(args):
    gid, out_dir, force = args
    p = out_dir / f"{gid}.npz"
    if p.exists() and not force:
        try:
            z = np.load(p, allow_pickle=False)
            n = len(z["z_t"]) + len(z["r_t"])
            z.close()
            if n > 0:
                return gid, "skip", n, ""
        except Exception:                                    # noqa: BLE001
            pass
    d, err = _get(gid)
    if d is None:
        return gid, "err", 0, err
    if not isinstance(d, list):
        return gid, "err", 0, "not a list"
    arr = _pack(d)
    n = len(arr["z_t"]) + len(arr["r_t"])
    if n == 0:
        return gid, "empty", 0, ""
    _save(out_dir, gid, arr)
    return gid, "ok", n, ""


def cmd_fetch(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gids = []
    if a.gids:
        gids = [int(x) for x in a.gids.split(",") if x.strip()]
    elif a.labels:
        d = pd.read_parquet(a.labels, columns=["gid"])
        gids = [int(x) for x in d.gid.dropna().unique() if x > 0]
    else:
        print("要给 --gids 或 --labels", file=sys.stderr)
        return 2
    if a.limit:
        gids = gids[:a.limit]
    print(f"待取 {len(gids)} 颗 → {out}（{a.workers} 路）", flush=True)

    todo = [(g, out, a.force) for g in gids]
    t0 = time.time()
    stats = {"ok": 0, "skip": 0, "empty": 0, "err": 0}
    errs = []
    done = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(_one, t): t[0] for t in todo}
        for fu in as_completed(futs):
            gid, st, n, err = fu.result()
            stats[st] += 1
            done += 1
            if st == "err":
                errs.append((gid, err))
            if done % 500 == 0 or done == len(todo):
                el = time.time() - t0
                rate = done / el
                print(f"[{done}/{len(todo)}] {stats} {el/60:.1f} min "
                      f"({rate*3600:.0f} 颗/h, 余 {(len(todo)-done)/max(rate,1e-9)/3600:.1f} h)",
                      flush=True)
    if errs:
        pd.DataFrame(errs, columns=["gid", "err"]).to_csv(
            out / "errors.csv", index=False, encoding="utf-8-sig")
    print(f"完成 {stats}，{time.time()-t0:.0f}s", flush=True)
    return 0 if stats["err"] < 0.1 * max(len(todo), 1) else 3


def cmd_stats(a):
    out = Path(a.out)
    files = list(out.glob("*.npz"))
    if not files:
        print("没有文件", file=sys.stderr)
        return 1
    nb = []
    nz = []
    if a.sample and a.sample < len(files):
        step = max(1, len(files) // a.sample)
        files = files[::step]
    for i, p in enumerate(files, 1):
        nb.append(p.stat().st_size)
        if not a.fast:
            try:
                z = np.load(p, allow_pickle=False)
                nz.append(len(z["z_t"]))
                z.close()
            except Exception:                                # noqa: BLE001
                pass
            if a.progress and i % 10000 == 0:
                print(f"  ... {i}/{len(files)}", file=sys.stderr)
    med = f"{np.median(nz):.0f}" if nz else "-"
    print(f"文件 {len(files)}  合计 {sum(nb)/1e9:.2f} GB  "
          f"均 {np.mean(nb)/1024:.1f} KB  中位 z 点数 {med}")
    if a.fast:
        print("（--fast：没读 npz，点数未统计）")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--labels", default="")
    f.add_argument("--gids", default="")
    f.add_argument("--out", default=str(DEFAULT_OUT))
    f.add_argument("--workers", type=int, default=8)
    f.add_argument("--limit", type=int, default=0)
    f.add_argument("--force", action="store_true")
    s = sub.add_parser("stats")
    s.add_argument("--out", default=str(DEFAULT_OUT))
    s.add_argument("--fast", action="store_true", help="只数文件/体积，不读 npz")
    s.add_argument("--sample", type=int, default=0, help="只抽样 N 个算点数")
    s.add_argument("--progress", action="store_true")
    a = ap.parse_args()
    return cmd_fetch(a) if a.cmd == "fetch" else cmd_stats(a)


if __name__ == "__main__":
    raise SystemExit(main())
