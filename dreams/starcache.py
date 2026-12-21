# -*- coding: utf-8 -*-
"""单星光变缓存：**任何一次远程取数都必须落盘**（ 项目纪律）。

为什么：
  · 出图/核验/预白化各自读一次同一颗星，NADC 单连接 30 KB/s 起步，
    一颗 1–3 MB；重复读 = 白烧时间和网络。
  · 出图链 `figure_one → block_for_star → remoteh5.remote_block`

存什么：
  `remoteh5.remote_block` 造出的「只含一颗星」的 Block 原样存下
  （meta/obs/mjd/attrs），约 20–50 KB。重建后 `Block.lightcurve(0)` 完全等价。

位置：
  （NVMe；按 stamp 分文件，不按块，读一颗星 0 请求）

纪律：
  · 只写 `remote_block` 这一处；所有上层（figure_one / vstar_export /
    verify / 预白化 / GUI）自动共享。
  · 写盘用 `.tmp.npz` + `os.replace`，绝不留下半包。
  · 读失败（旧版本/截断）删掉重取，不静默用坏缓存。
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from . import config as CFG

DIR = CFG.STAR_CACHE_DIR
VERSION = 1


def path(stamp, star_id, band="z") -> Path:
    return DIR / f"{stamp}_{int(star_id)}_{band}.npz"


def has(stamp, star_id, band="z") -> bool:
    p = path(stamp, star_id, band)
    try:
        return p.exists() and p.stat().st_size > 0
    except OSError:
        return False


def save(block, stamp, star_id, band="z") -> Path:
    """把单星 Block 原子写盘。失败抛异常，调用方决定是否吞掉。"""
    DIR.mkdir(parents=True, exist_ok=True)
    p = path(stamp, star_id, band)
    tmp = p.with_name(p.name + ".tmp.npz")
    with open(tmp, "wb") as fh:
        np.savez_compressed(
            fh,
            version=np.int16(VERSION),
            meta=block.meta,
            obs=block.obs,
            mjd=np.asarray(block.mjd, dtype=np.float64),
            attrs=np.array([block.mag_zero, block.f_limit, block.n_frame], dtype=np.float64),
            stamp=np.array(str(stamp)),
            band=np.array(str(band)),
        )
    os.replace(tmp, p)
    return p


def load(p) -> "object":
    """读回单星 Block；版本/字段不对就抛异常，让调用方删缓存重取。"""
    from . import npzcache as C

    z = np.load(p, allow_pickle=False)
    try:
        if int(z["version"]) != VERSION:
            raise ValueError(f"cache version {int(z['version'])} != {VERSION}")
        b = C.Block.__new__(C.Block)
        b.stamp = str(z["stamp"])
        b.band = str(z["band"])
        b.meta = z["meta"]
        b.obs = z["obs"]
        b.mjd = z["mjd"]
        mz, f_lim, n_frame = z["attrs"]
        b.mag_zero = float(mz)
        b.f_limit = float(f_lim)
        b.n_frame = int(n_frame)
        b._bounds = np.searchsorted(b.obs["star_idx"], np.arange(len(b.meta) + 1))
        b._tsec = None
        b._gid = None
        b.from_cache = True
        return b
    finally:
        z.close()


def stats():
    """缓存账目：文件数、总大小、按 band 分布。"""
    DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(DIR.glob("*.npz"))
    tot = sum(p.stat().st_size for p in files)
    bands = {}
    for p in files:
        b = p.stem.rsplit("_", 1)[-1]
        bands[b] = bands.get(b, 0) + 1
    return dict(files=len(files), bytes=tot, mb=round(tot / 1e6, 1), bands=bands,
                dir=str(DIR))
