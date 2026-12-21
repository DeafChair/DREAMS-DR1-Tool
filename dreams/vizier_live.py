# -*- coding: utf-8 -*-
"""VizieR 在线锥形查询 —— 用目前**还活着**的 CDS 镜像查已知。

## 为什么需要它

`contracts.GATE_TABLES` 里有 13 张 mirror 表，而 `knowncat` 过去只覆盖 2 张
（Milliquas / ATLAS / WISE / CRTS / Arevalo / TESS周期变星 / g模脉动 /
单正弦变星 / QSO-Fu2025 / Quaia / NEWS-QSO）在单目标核验里**从来没查过**。
快照还有两个暗病：不会更新，而且重拉依赖的 China-VO 已经挂了。

## 为什么之前放弃，以及那个结论错在哪

同一张 VSX，换站后 1 行命中。两个独立坑叠出来的假象：

1. **astroquery 默认站是死的**。`conf.server = 'vizier.cds.unistra.fr'`，
   实测卡 14.78 s 后返回**空表** —— 不是异常，是空。空表即 0 行，直接
   被读成"没有"。这是最坏的失败形态，和 China-VO 那个 200+Postgres 同源。
   `-c.rs=0.01` 等于 0.6 角秒，Vega 的 VSX 坐标差几角秒就查不到。


| 端点 | 结果 |
|---|---|
| vizier.cfa.harvard.edu | 1.26 s 真数据 · **首选** |
| vizier.idia.ac.za     | 2.87 s 真数据 · 备用 |
| vizier.nao.ac.jp      | 3.17 s 真数据，但**只有 http** |
| vizier.china-vo.org   | HTTP 200 + `Postgres connect error` |
| vizier.cds.unistra.fr | 404（主机活着，viz-bin 整条路径没了） |

⚠️ `astroquery/vizier/core.py` 里是 `"https://" + VIZIER_SERVER + "/viz-bin/"`，
**硬编码 https**，所以只有 http 的 NAOJ 配不进来。这是上游行为，绕不过。

## 三条判据（对齐 knowncat 的纪律）

1. **哨兵**：端点必须查得到 Vega（`alf Lyr`，VSX 里必然有）。查不到 ⇒ 端点死
   ⇒ 全部结果标 `ERR`。绝不把死站的空表读成"没有"（门 6）。
2. **NONE ≠ NOCOV**：主查询 0 行时，再查目标周围 0.5° 内该表有没有任何源。
   有源 ⇒ 表覆盖此区 ⇒ `NONE`；无源 ⇒ `NOCOV`。两者结论完全不同。
3. **不用默认 ROW_LIMIT=50**：bulge 天区一颗星 5″ 内常超 50 源，默认值会
   **静默截断**，命中变未命中。这里一律 `row_limit=-1`。
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import contracts as K
from . import gate as G

# ── 端点池 ─────────────────────────────────────────────────────────────
# 只放实测能出数据的，按延迟排序。死站不放进来 —— 重试死站只是浪费时间。
SERVER_POOL = ('vizier.cfa.harvard.edu', 'vizier.idia.ac.za')

# 哨兵：Vega 在 VSX 里必然有。60″ 是为了容忍 J2000 毫角秒级差异。
SENTINEL = dict(catalog='B/vsx/vsx', ra=279.2347, dec=38.7837,
                radius_arcsec=60.0, label='alf Lyr', min_rows=1)

_STATE = {'checked': False, 'server': None, 'report': None}


# ══════════════════════════════════════════════════════════════════════
def _vizier(server, row_limit, timeout):
    from astroquery.vizier import Vizier
    return Vizier(columns=['**'], row_limit=row_limit,
                  vizier_server=server, timeout=timeout)


def _coord(ra, dec):
    from astropy.coordinates import SkyCoord
    from astropy import units as u
    return SkyCoord(float(ra), float(dec), unit='deg')


def _nrows(res):
    return sum(len(t) for t in res) if res else 0


def _query(server, catalog, ra, dec, radius_arcsec, row_limit=-1, timeout=60):
    """→ (astropy Table | None, err_str | None)。异常信息不吞，原样带回来。

    ★★ `cache=False` 是必须的，别删。astroquery 默认开**磁盘缓存**
    而且跨进程生效。不吃这个苦头认不出来：加了缓存后同一张表从 1.4 s 掉到 11 ms
    且返回旧的空结果，看起来像"查询很快、确实没有"，实际压根没打服务端。
    """
    from astropy import units as u
    rad = float(radius_arcsec) * u.arcsec
    try:
        V = _vizier(server, row_limit, timeout)
        res = V.query_region(_coord(ra, dec), radius=rad, catalog=catalog,
                             cache=False)
    except Exception as exc:                                          # noqa: BLE001
        return None, f'{type(exc).__name__}: {str(exc)[:110]}'
    if not res:
        return None, None                     # 没有表 ≠ 出错，交给调用方按 0 行处理
    return res[0], None


# ══════════════════════════════════════════════════════════════════════
def health(force=False):
    """哨兵探活。结果进程内缓存，除非 force。

    → dict(ok, server, ms, rows, tried=[{server,rows|error,ms}])
    """
    if _STATE['checked'] and not force:
        return _STATE['report']

    rep = dict(ok=False, server=None, ms=None, rows=0, tried=[])
    for srv in SERVER_POOL:
        t0 = time.time()
        tbl, err = _query(srv, SENTINEL['catalog'], SENTINEL['ra'],
                          SENTINEL['dec'], SENTINEL['radius_arcsec'],
                          row_limit=5, timeout=30)
        ms = int((time.time() - t0) * 1000)
        n = 0 if tbl is None else len(tbl)
        rep['tried'].append(dict(server=srv, rows=n, ms=ms,
                                 **({'error': err} if err else {})))
        if err is None and n >= SENTINEL['min_rows']:
            rep.update(ok=True, server=srv, ms=ms, rows=n)
            break

    _STATE.update(checked=True, server=rep['server'], report=rep)
    return rep


def server():
    """当前可用端点主机名；全死返回 None。"""
    return health()['server']


# ══════════════════════════════════════════════════════════════════════
def _sep_arcsec(ra, dec, tbl):
    """用 astropy 算角距（不自己写平面近似，免得跟 knowncat 差出第二个版本）。"""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    df = tbl.to_pandas()
    rac, decc = G.pick_radec(df)
    if rac is None or decc is None:
        return None, None, None
    ras = np.asarray(df[rac], dtype=float)
    des = np.asarray(df[decc], dtype=float)
    ok = np.isfinite(ras) & np.isfinite(des)
    if not ok.any():
        return None, None, None
    sep = _coord(ra, dec).separation(
        SkyCoord(ras[ok], des[ok], unit='deg')).arcsec
    return np.asarray(sep), df.loc[ok].reset_index(drop=True), ok


def _pick_meta(df):
    """名字/周期/类型列 —— 复用 gate 的候选表，不另写一套。"""
    nc = G.pick_col(df, G.NAME_COLS)
    pc = G.pick_col(df, G.PER_COLS, exclude=(nc,))
    tc = G.pick_col(df, G.TYPE_COLS, exclude=(nc, pc))
    return nc, pc, tc


def cone(tag, catalog, ra, dec, radii=(5, 10, 30), srv=None, probe_deg=0.5,
         timeout=60):
    """单张表的锥形查询。四态 HIT / NONE / NOCOV / ERR。

    半径给几档就按几档统计，但**只发一次请求**（用最大半径查，本地分档）。
    """
    out = dict(table=tag, catalog=catalog, radii={},
               source=f'VizieR@{srv or "?"}')

    rpt = health()
    if not rpt['ok']:
        out.update(status='ERR',
                   note='全部端点不可用：' + '；'.join(
                       f"{t['server']} {t.get('error') or ('0 行' if t['rows'] == 0 else '')}"
                       for t in rpt['tried']))
        return out

    srv = srv or rpt['server']
    out['source'] = f'VizieR@{srv}'
    rmax = float(max(radii))

    tbl, err = _query(srv, catalog, ra, dec, rmax, row_limit=-1, timeout=timeout)

    # 主查询抛异常时换端点重试一次 —— 这是唯一的自动降级，避免逐表重试拖死
    if err:
        for alt in SERVER_POOL:
            if alt == srv:
                continue
            tbl, err2 = _query(alt, catalog, ra, dec, rmax, row_limit=-1,
                               timeout=timeout)
            if not err2:
                out['source'] = f'VizieR@{alt}（{srv} 失败后切）'
                srv, err = alt, None
                break
            err = f'{err} / {alt}: {err2}'
    if err:
        out.update(status='ERR', note=err)
        return out

    if tbl is None or len(tbl) == 0:
        # ── 0 行：必须再判一次"表到底覆不覆盖这个天区" ──────────────────
        probe, perr = _query(srv, catalog, ra, dec, probe_deg * 3600.0,
                             row_limit=1, timeout=timeout)
        if perr:
            out.update(status='NONE', coverage='unknown',
                       note=f'{rmax:.0f}″ 内 0 条；覆盖探针失败（{perr[:60]}）')
            return out
        n_probe = 0 if probe is None else len(probe)
        if n_probe == 0:
            out.update(status='NOCOV', coverage='none',
                       note=f'{rmax:.0f}″ 内 0 条，且 {probe_deg:g}° 内也无任何源 '
                            f'⇒ 判为不覆盖此天区（极稀疏的表也会落到这里，'
                            f'见 coverage=sparse_or_none）')
            out['coverage_detail'] = 'sparse_or_none'
        else:
            out.update(status='NONE', coverage='covered',
                       note=f'{rmax:.0f}″ 内 0 条（{probe_deg:g}° 内有源，表覆盖此区）')
        return out

    sep, df, _ = _sep_arcsec(ra, dec, tbl)
    if sep is None:
        out.update(status='ERR', note='返回表里找不到可用坐标列：'
                                      + ','.join(list(tbl.colnames)[:8]))
        return out

    for r in radii:
        out['radii'][str(r)] = int((sep < float(r)).sum())

    i = int(np.argmin(sep))
    nc, pc, tc = _pick_meta(df)
    # VizieR 的空值是 '--' 这种字符串，必须先过 pd_num 再格式化，别直接 float()
    per_val = pd_num(df[pc].iloc[i]) if pc else None
    out.update(
        n_cone=int(len(sep)),
        nearest_arcsec=round(float(sep[i]), 2),
        nearest_name=(str(df[nc].iloc[i]) if nc else None),
        nearest_period=(round(per_val, 6) if per_val is not None else None),
        nearest_type=(str(df[tc].iloc[i]) if tc else None),
        status='HIT' if out['radii'][str(radii[0])] > 0 else 'NONE',
        coverage='covered',
    )
    out['note'] = (f"{out['radii'][str(radii[0])]} 条在 {radii[0]}″ 内，"
                   f"最近 {out['nearest_arcsec']}″")
    return out


def pd_num(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


# ══════════════════════════════════════════════════════════════════════
def gate_tables(tags=None, exclude=()):
    """默认查哪些表 —— 直接吃 `contracts.GATE_TABLES` 的 mirror 项。

    铁律 7：过门表清单唯一来源是 GATE_TABLES，这里不另开一份。
    `exclude` 用来跳过"本地已有可信快照"的表（knowncat 的 MIRROR_TSV），
    免得同一张 VSX 在报告里出两行。
    """
    items = [t for t in K.GATE_TABLES if t.source == 'mirror' and t.table]
    if tags:
        want = set(tags)
        items = [t for t in items if t.tag in want]
    if exclude:
        skip = set(exclude)
        items = [t for t in items if t.tag not in skip]
    return items


def check_many(ra, dec, tags=None, radii=(5, 10, 30), workers=4, verbose=False,
               exclude=()):
    """并发查多张表 → list[dict]，与 `knowncat._cone` 同结构。

    并发是因为这是纯网络等待：11 张表串行 ≈ 40 s，4 线程 ≈ 12 s。
    """
    items = gate_tables(tags, exclude=exclude)
    if not items:
        return []

    rpt = health()
    if not rpt['ok']:
        return [dict(table=t.tag, catalog=t.table, status='ERR', radii={},
                     source='VizieR(全部端点不可用)',
                     note='哨兵失败：' + '；'.join(
                         f"{x['server']}→{x.get('error') or '0 行'}"
                         for x in rpt['tried']))
                for t in items]

    srv = rpt['server']
    out = [None] * len(items)

    def _one(i, t):
        # 单表崩了不能连带整批 —— 但也不许静默：崩的那张要落 ERR 并保留原因
        t0 = time.time()
        try:
            out[i] = cone(t.tag, t.table, ra, dec, radii=radii, srv=srv)
        except Exception as exc:                                      # noqa: BLE001
            out[i] = dict(table=t.tag, catalog=t.table, status='ERR', radii={},
                          source=f'VizieR@{srv}',
                          note=f'{type(exc).__name__}: {str(exc)[:110]}')
        out[i]['ms'] = int((time.time() - t0) * 1000)
        if verbose:
            print(f"    {t.tag:14s} {out[i]['status']:6s} {out[i]['ms']:>5} ms  "
                  f"{str(out[i].get('note', ''))[:58]}")

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        for i, t in enumerate(items):
            ex.submit(_one, i, t)
    return [x for x in out if x is not None]


# ══════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')

    print('── 哨兵 ──')
    r = health(force=True)
    for t in r['tried']:
        print(f"   {t['server']:26s} {t['ms']:>6} ms  rows={t['rows']}"
              f"  {t.get('error', '')}")
    print(f"   → {'可用 ' + str(r['server']) if r['ok'] else '全部不可用'}")

    if not r['ok']:
        raise SystemExit(1)

    ra = float(sys.argv[1]) if len(sys.argv) > 1 else SENTINEL['ra']
    dec = float(sys.argv[2]) if len(sys.argv) > 2 else SENTINEL['dec']
    print(f'\n── 锥形 {ra:.5f} {dec:+.5f}（13 张 mirror 表）──')
    t0 = time.time()
    rows = check_many(ra, dec, verbose=True)
    n_ok = sum(1 for x in rows if x['status'] != 'ERR')
    print(f'\n   {len(rows)} 张表 / {n_ok} 张成功 / {time.time()-t0:.1f} s')
