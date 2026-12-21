"""路径配置。

所有目录都可以用环境变量覆盖；没有设置时，默认放在当前工作目录下的
``data/``、``cache/``、``figs/``、``tables/`` 等子目录里。

环境变量
--------
DREAMS_ROOT           项目根目录，默认当前目录
DREAMS_H5_DIR         本地 h5 块目录，默认 <root>/data/lightcurve
DREAMS_CACHE_DIR      npz 缓存目录，默认 <root>/cache
DREAMS_STAR_CACHE_DIR 单星缓存目录，默认 <cache>/stars
DREAMS_FIG_DIR        出图目录，默认 <root>/figs
DREAMS_TABLE_DIR      本地星表目录，默认 <root>/tables
DREAMS_GATE_AREA      已知星表镜像缓存目录，默认 <tables>/gate_area
DREAMS_MANIFEST       NADC manifest.json 路径，默认 <root>/manifest.json
DREAMS_CATALOG        DREAMS 星表 h5 路径，默认 <root>/data/catalog/DREAMS_star_catalog_v1.h5
DREAMS_PACK_DIR       单目标核验 pack 缓存，默认 <cache>/packs
"""

from __future__ import annotations

import os
from pathlib import Path


def _path(name: str, default: Path) -> Path:
    raw = os.environ.get(name, "").strip()
    return Path(raw).expanduser().resolve() if raw else default.expanduser().resolve()


ROOT = _path("DREAMS_ROOT", Path.cwd())
LC_DIR = _path("DREAMS_H5_DIR", ROOT / "data" / "lightcurve")
CACHE_DIR = _path("DREAMS_CACHE_DIR", ROOT / "cache")
STAR_CACHE_DIR = _path("DREAMS_STAR_CACHE_DIR", CACHE_DIR / "stars")
FIG_DIR = _path("DREAMS_FIG_DIR", ROOT / "figs")
TABDIR = _path("DREAMS_TABLE_DIR", ROOT / "tables")
GATE_AREA = _path("DREAMS_GATE_AREA", TABDIR / "gate_area")
MANIFEST = _path("DREAMS_MANIFEST", ROOT / "manifest.json")
CATALOG = _path(
    "DREAMS_CATALOG",
    ROOT / "data" / "catalog" / "DREAMS_star_catalog_v1.h5",
)
PACK_DIR = _path("DREAMS_PACK_DIR", CACHE_DIR / "packs")
