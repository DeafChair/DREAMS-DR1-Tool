# -*- coding: utf-8 -*-
"""已知星表核验（单目标，离线优先）。

## 为什么单独一个模块

OGLE/ASAS-SN 现读 parquet、Gaia 换三个端点、ZTF 试两次半径。换个目标就得重拼一遍，
而且每次都可能忘掉一条铁律。这里把它固定成一次调用：

    from dreams.knowncat import check_all
    res = check_all(ra, dec, gate_rows=...)      # → list[dict]

## 三条纪律（写死在返回结构里）

1. **ERR ≠ 无**。拿不到就 `status='ERR'` 并写原因，绝不出现在"无命中"里（门 6）。
2. **覆盖要单独记账**。CRTS 本地表只到 dec=−19.7°；目标在 −28° 时正确答案是
   `status='NOCOV'`（无覆盖），不是 `NONE`（无记录）。两者结论完全不同。
3. **半径**。默认同时给 5″ / 10″ / 30″ 三个，报告里写清用的是哪个；
   混源判据用 5″，与 `catalog_check.GATE_TABLES` 一致。

## 数据来源（按可靠性排序）

| 表 | 来源 | 备注 |
|---|---|---|
| Gaia DR3 变星分类 | Gaia TAP+ `sync`（ADQL） | 端点 `/tap-server/tap/sync`，不是 `/tap` |
| ZTF 光变 | IRSA `nph_light_curves` | `RowsRetrieved=0` = 该位置无源 |
| SIMBAD | SIMBAD TAP（best-effort） | 挂就 ERR |

复测证明那是**两个独立的坑叠出来的假象**，不是服务不行：

1. astroquery 默认站是 `vizier.cds.unistra.fr`，实测卡 14.78 s 后返回**空表**
   （不是异常）。空表 = 0 行，直接被读成"没有"。
   等于 0.6 角秒，Vega 差几角秒就查不到。

换到哈佛镜像、换成 `-c.r/-c.u` 之后，同一颗 Vega 1 行命中。现在网络查已知走
`dreams.vizier_live`（astroquery + 哨兵 + 四态），覆盖 `GATE_TABLES` 里 13 张
mirror 表中本地快照覆盖不到的 11 张。
"""
from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import contracts as K

OP = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # 直连，清代理（VPN 残留会杀请求）
UA = {'User-Agent': 'DREAMS-verify/1.0'}
GAIA_SYNC = 'https://gea.esac.esa.int/tap-server/tap/sync'
SIMBAD_SYNC = 'https://simbad.cfa.harvard.edu/simbad/sim-tap/sync'
ZTF_LC = 'https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves'
PS1_NAMES = 'https://ps1images.stsci.edu/cgi-bin/ps1filenames.py'
PS1_CUT = 'https://ps1images.stsci.edu/cgi-bin/fitscut.cgi'

GATE_AREA = K.GATE_AREA

# tag → (路径, 坐标列, 名字列, 周期列, 类型列, min_rows)
LOCAL_PARQUET = {
    'OGLE': ('ogle_ocvs2.parquet', 'ra', 'dec', 'name', 'period_d', 'sub', 500_000),
    'ASAS-SN': ('asassn.parquet', 'RAdeg', 'DEdeg', 'ASASSN-V', 'Perd', 'Type', 100_000),
    'CRTS': ('crts_local.parquet', 'RAJ2000', 'DEJ2000', 'CRTS', 'Per', 'Cl', 1_000),

    #   每行都是真实 VVV 光变的变星（表里没有"非变星"类），按"有就算"。
    'VVV-RRab': ('vvv_rrab_zoccali.parquet', 'RAJ2000', 'DEJ2000', 'ID', 'Per', '', 10_000),
    'VIVACE': ('vivace.parquet', 'RA_ICRS', 'DE_ICRS', 'VIVACE', 'Period', 'Class', 300_000),
}
# tag → (tsv 文件名, 名字列, 周期列, 类型列, min_rows)
MIRROR_TSV = {
    'VSX': ('VSX.tsv', 'Name', 'Period', 'Type', 100_000),
    'Gaia文献': ('Gaia文献.tsv', 'pCat', 'pPer', 'pvarTypes', 10_000),
}

_CACHE: dict = {}


# ══════════════════════════════════════════════════════════════════
def _sep_arcsec(ra, dec, ras, decs):
    cosd = math.cos(math.radians(dec))
    return 3600.0 * np.hypot((np.asarray(ras, float) - ra) * cosd,
                             np.asarray(decs, float) - dec)


def _load_parquet(tag):
    if tag in _CACHE:
        return _CACHE[tag]
    fname, cra, cde, cname, cper, ctype, min_rows = LOCAL_PARQUET[tag]
    p = K.TABDIR / fname
    if not p.exists():
        _CACHE[tag] = dict(err=f'本地缺 {fname}')
        return _CACHE[tag]
    df = pd.read_parquet(p)
    for c in (cra, cde):
        if c not in df.columns:
            _CACHE[tag] = dict(err=f'缺坐标列 {c}')
            return _CACHE[tag]
    A = pd.to_numeric(df[cra], errors='coerce').to_numpy(float)
    D = pd.to_numeric(df[cde], errors='coerce').to_numpy(float)
    ok = np.isfinite(A) & np.isfinite(D)
    name = df[cname].astype(str).to_numpy() if cname in df.columns else None
    per = (pd.to_numeric(df[cper], errors='coerce').to_numpy(float)
           if cper in df.columns else None)
    vtype = df[ctype].astype(str).to_numpy() if ctype in df.columns else None
    _CACHE[tag] = dict(ra=A[ok], dec=D[ok], name=name[ok] if name is not None else None,
                       per=per[ok] if per is not None else None,
                       vtype=vtype[ok] if vtype is not None else None,
                       n=int(ok.sum()), min_rows=min_rows, src=f'local {fname}')
    return _CACHE[tag]


def _load_mirror_tsv(tag):
    from . import gate as G
    if tag in _CACHE:
        return _CACHE[tag]
    fname, cname, cper, ctype, min_rows = MIRROR_TSV[tag]
    p = GATE_AREA / fname
    df = G.parse_asu(p) if p.exists() else None
    if df is None or len(df) == 0:
        _CACHE[tag] = dict(err=f'mirror 缓存 {fname} 空/缺')
        return _CACHE[tag]
    rac, dec = G.pick_radec(df)
    if rac is None:
        _CACHE[tag] = dict(err='找不到坐标列')
        return _CACHE[tag]
    A = pd.to_numeric(df[rac], errors='coerce').to_numpy(float)
    D = pd.to_numeric(df[dec], errors='coerce').to_numpy(float)
    ok = np.isfinite(A) & np.isfinite(D)
    _CACHE[tag] = dict(
        ra=A[ok], dec=D[ok],
        name=df[cname].astype(str).to_numpy()[ok] if cname in df.columns else None,
        per=(pd.to_numeric(df[cper], errors='coerce').to_numpy(float)[ok]
             if cper in df.columns else None),
        vtype=df[ctype].astype(str).to_numpy()[ok] if ctype in df.columns else None,
        n=int(ok.sum()), min_rows=min_rows, src=f'mirror 缓存 {fname}')
    return _CACHE[tag]


def _cone(tag, d, ra, dec, radii):
    if 'err' in d:
        return dict(table=tag, status='ERR', note=d['err'], radii={})
    if d['n'] < d['min_rows']:
        return dict(table=tag, status='ERR',
                    note=f"行数 {d['n']:,} < 门 {d['min_rows']:,}（表不完整）", radii={})
    dec_lo, dec_hi = float(np.nanmin(d['dec'])), float(np.nanmax(d['dec']))
    cov = dec_lo - 0.5 <= dec <= dec_hi + 0.5
    sep = _sep_arcsec(ra, dec, d['ra'], d['dec'])
    out = {}
    for r in radii:
        m = sep < r
        out[str(r)] = int(m.sum())
    i = int(np.argmin(sep))
    near = max(sep[i], 0.0)
    hit = dict(table=tag, n_table=d['n'], src=d['src'],
               nearest_arcsec=round(float(near), 2),
               nearest_name=(d['name'][i] if d['name'] is not None else None),
               nearest_period=(None if d['per'] is None or not np.isfinite(d['per'][i])
                               else round(float(d['per'][i]), 6)),
               nearest_type=(d['vtype'][i] if d['vtype'] is not None else None),
               radii=out, coverage=[round(dec_lo, 2), round(dec_hi, 2)])
    if not cov:
        hit['status'] = 'NOCOV'
        hit['note'] = f'表 dec 覆盖 {dec_lo:.1f}..{dec_hi:.1f}°，目标 {dec:.2f}° 在外'
    elif out[str(radii[0])] > 0:
        hit['status'] = 'HIT'
        hit['note'] = f"{out[str(radii[0])]} 条在 {radii[0]}″ 内"
    else:
        hit['status'] = 'NONE'
        hit['note'] = f"{radii[0]}″ 内 0 条，最近 {near:.2f}″"
    return hit


# ══════════════════════════════════════════════════════════════════
def gaia(ra, dec, radius_arcsec=5.0, timeout=120):
    """Gaia DR3：对应体 + 变星分类 + 20″ 邻居。端点必须是 /tap/sync。"""
    rad = radius_arcsec / 3600.0

    def tap(q):
        body = urllib.parse.urlencode({'REQUEST': 'doQuery', 'LANG': 'ADQL',
                                       'FORMAT': 'json', 'QUERY': q}).encode()
        with OP.open(urllib.request.Request(GAIA_SYNC, data=body, headers=UA),
                     timeout=timeout) as r:
            return json.loads(r.read().decode('utf-8', 'replace'))

    out = dict(table='Gaia DR3')
    try:
        j = tap("SELECT g.source_id, g.ra, g.dec, g.phot_g_mean_mag, g.bp_rp, "
                "g.parallax, g.ruwe, g.phot_variable_flag, v.best_class_name, "
                "v.best_class_score FROM gaiadr3.gaia_source AS g "
                "LEFT OUTER JOIN gaiadr3.vari_classifier_result AS v "
                "ON v.source_id = g.source_id WHERE 1=CONTAINS("
                f"POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {rad}))")
    except Exception as e:                                            # noqa: BLE001
        out.update(status='ERR', note=f'TAP 失败 {repr(e)[:80]}')
        return out
    cols = [c['name'] for c in j['metadata']]
    rows = [dict(zip(cols, r)) for r in j['data']]
    if not rows:
        out.update(status='NOCOV', note=f'{radius_arcsec:.0f}″ 内无 Gaia 源')
        return out
    # 取最近的那颗做"对应体"（Gaia 位置精度 ≪ 1″）
    best = min(rows, key=lambda d: _sep_arcsec(ra, dec, [d['ra']], [d['dec']])[0])
    sep = float(_sep_arcsec(ra, dec, [best['ra']], [best['dec']])[0])
    out.update(status='HIT' if sep < 2.0 else 'NEAR',
               sep_arcsec=round(sep, 3), source_id=int(best['source_id']),
               G=best['phot_g_mean_mag'], bp_rp=best['bp_rp'],
               parallax=best['parallax'], ruwe=best['ruwe'],
               var_flag=best['phot_variable_flag'],
               var_class=best.get('best_class_name'),
               var_score=best.get('best_class_score'),
               n_in_cone=len(rows),
               note=(f'变星分类 {best.get("best_class_name") or "无记录"}'))
    try:
        j2 = tap("SELECT source_id, ra, dec, phot_g_mean_mag, bp_rp, "
                 "DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', "
                 f"{ra:.6f}, {dec:.6f})) * 3600 AS sep_arcsec "
                 "FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
                 f"CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, 0.00556)) ORDER BY sep_arcsec")
        c2 = [c['name'] for c in j2['metadata']]
        nb = [dict(zip(c2, r)) for r in j2['data']]
        out['neighbours'] = [dict(sep_arcsec=round(float(d['sep_arcsec']), 2),
                                  G=d['phot_g_mean_mag'], bp_rp=d['bp_rp'],
                                  source_id=int(d['source_id'])) for d in nb[:8]]
        if out['neighbours']:
            dm = [d for d in out['neighbours']
                  if d['sep_arcsec'] > 1.0 and d['G'] is not None
                  and out.get('G') is not None and d['G'] < out['G']
                  and d['sep_arcsec'] < 3.0]
            out['bright_neighbour_3arcsec'] = dm[0] if dm else None
    except Exception as e:                                            # noqa: BLE001
        out['neighbours'] = None
        out['neighbours_err'] = repr(e)[:80]
    return out


def simbad(ra, dec, radius_arcsec=3.0, timeout=25):
    """SIMBAD（best-effort）。挂了就 ERR，不当"无"。"""
    q = ('SELECT b.main_id, b.ra, b.dec, i.id AS otype FROM basic AS b '
         'JOIN ident AS i ON i.oidref = b.oid '
         f"WHERE 1=CONTAINS(POINT('ICRS', b.ra, b.dec), CIRCLE('ICRS', {ra:.6f}, "
         f'{dec:.6f}, {radius_arcsec/3600.0}))')
    try:
        body = urllib.parse.urlencode({'REQUEST': 'doQuery', 'LANG': 'ADQL',
                                       'FORMAT': 'json', 'QUERY': q}).encode()
        with OP.open(urllib.request.Request(SIMBAD_SYNC, data=body, headers=UA),
                     timeout=timeout) as r:
            j = json.loads(r.read().decode('utf-8', 'replace'))
        cols = [c['name'] for c in j['metadata']]
        rows = [dict(zip(cols, x)) for x in j['data']]
        return dict(table='SIMBAD', status='HIT' if rows else 'NONE', n=len(rows),
                    note=(str(rows[0]['main_id']) if rows else '0 行'))
    except Exception as e:                                            # noqa: BLE001
        return dict(table='SIMBAD', status='ERR', note=f'不可用 {repr(e)[:70]}')


def ztf(ra, dec, radii_arcsec=(2.0, 10.0), timeout=240):
    """ZTF 光变曲线存在性（IRSA）。返回每个半径的行数。"""
    out = dict(table='ZTF', radii={})
    last = ''
    for rad in radii_arcsec:
        url = (f'{ZTF_LC}?POS=CIRCLE+{ra:.6f}+{dec:.6f}+{rad/3600.0:.6f}'
               '&BANDNAME=g,r,i&BAD_CATFLAGS_MASK=32768&FORMAT=ipac_table')
        try:
            with OP.open(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                txt = r.read().decode('utf-8', 'replace')
            n = 0
            for ln in txt.splitlines():
                if ln.startswith('\\RowsRetrieved'):
                    n = int(ln.split('=')[1])
            out['radii'][str(rad)] = n
        except Exception as e:                                        # noqa: BLE001
            out['radii'][str(rad)] = None
            last = repr(e)[:80]
    vals = [v for v in out['radii'].values()]
    if all(v is None for v in vals):
        out.update(status='ERR', note=f'IRSA 失败 {last}')
    elif any(v and v > 0 for v in vals):
        out.update(status='HIT', note=f"有光变曲线 {out['radii']}")
    else:
        out.update(status='NONE', note=f"各半径均 RowsRetrieved=0 {out['radii']}")
    return out


def ps1_cutout(ra, dec, out_png, size=80, timeout=180):
    """任意坐标的 PS1 彩色合成（y/i/g → R/G/B）。返回 dict(status, path, files)。

    ★ size 是**像素数**，PS1 stack 的 pixel scale = 0.25″/px，所以
      size=80 → 视场 20″，正好配 `fig6.sixpanel` 的 ps1_fov=20.0（默认）。
      原来默认 160（= 40″）而 fig6 按 20″ 算红圈半径，导致图注写 2″、实际画 4″，
      改默认之前先确认没有别的调用方依赖 40″。
    """
    try:
        u = f'{PS1_NAMES}?ra={ra}&dec={dec}&filters=griy&type=stack'
        with OP.open(urllib.request.Request(u, headers=UA), timeout=timeout) as r:
            txt = r.read().decode('utf-8', 'replace')
        files = {}
        for ln in txt.splitlines()[1:]:
            f = ln.split()
            if len(f) >= 8 and f[6] == 'stack':
                files[f[4]] = f[7]
        if not {'g', 'i', 'y'} <= set(files):
            return dict(status='ERR', note=f'ps1filenames 缺波段 {sorted(files)}')
        cut = (f'{PS1_CUT}?red={files["y"]}&green={files["i"]}&blue={files["g"]}'
               f'&x={ra}&y={dec}&size={size}&wcs=1&asinh=True&autoscale=98&format=png')
        with OP.open(urllib.request.Request(cut, headers=UA), timeout=timeout) as r:
            b = r.read()
        if b[:8] != b'\x89PNG\r\n\x1a\n':
            return dict(status='ERR', note='fitscut 返回非 PNG')
        Path(out_png).write_bytes(b)
        return dict(status='OK', path=str(out_png), bytes=len(b), files=files)
    except Exception as e:                                            # noqa: BLE001
        return dict(status='ERR', note=repr(e)[:120])


# ══════════════════════════════════════════════════════════════════
def check_all(ra, dec, radii=(5, 10, 30), do_network=True, quiet=False,
              vizier=True, vizier_tags=None):
    """逐张表核验。返回 (rows, gaia_dict, ps1_dict)。rows 每项一个 table。

    `vizier=True` 时额外走 `dreams.vizier_live` 在线查 `GATE_TABLES` 里
    **本地快照覆盖不到**的 mirror 表（11 张）。已经走本地缓存的 VSX / Gaia文献
    默认跳过 —— 快照是整表、可信，重复查只会让报告出两行同名结论。
    要强制在线复核它们，传 `vizier_tags=('VSX','Gaia文献')`。
    """
    rows = []
    need_online = []
    for tag in LOCAL_PARQUET:
        rows.append(_cone(tag, _load_parquet(tag), ra, dec, radii))
    for tag in MIRROR_TSV:
        r = _cone(tag, _load_mirror_tsv(tag), ra, dec, radii)
        rows.append(r)
        # 快照只贴了 DREAMS 天区（dec −32..−28）。天区外的目标在这里**必然** NOCOV，
        # 那是"表没覆盖"而不是"没有这颗星" —— 必须在线补查，否则天区外一律查不到。
        if r['status'] in ('NOCOV', 'ERR'):
            need_online.append(tag)

    if vizier and do_network:
        try:
            from . import vizier_live as VL
            if vizier_tags:
                rows.extend(VL.check_many(ra, dec, tags=vizier_tags, radii=radii))
            else:
                # GATE_TABLES 里的 mirror 表，减去本地已有可信来源的（否则同名出两行）
                rows.extend(VL.check_many(
                    ra, dec, radii=radii,
                    exclude=tuple(LOCAL_PARQUET) + tuple(MIRROR_TSV)))
                for r in (VL.check_many(ra, dec, tags=need_online, radii=radii)
                          if need_online else []):
                    for i, old in enumerate(rows):      # 替换，不追加
                        if old['table'] == r['table']:
                            rows[i] = r
                            break
                    else:
                        rows.append(r)
        except Exception as exc:                                      # noqa: BLE001
            # 整块崩了也要留痕 —— 不许静默少十几张表
            rows.append(dict(table='VizieR(在线)', status='ERR', radii={},
                             note=f'{type(exc).__name__}: {str(exc)[:100]}'))
    elif vizier and not do_network:
        rows.append(dict(table='VizieR(在线)', status='ERR', radii={},
                         note='--no-network'))

    rows.append(simbad(ra, dec) if do_network else
                dict(table='SIMBAD', status='ERR', note='--no-network'))
    g = gaia(ra, dec) if do_network else dict(status='ERR', note='--no-network')
    z = ztf(ra, dec) if do_network else dict(status='ERR', note='--no-network')
    rows.append(dict(table='ZTF', status=z['status'], note=z['note'],
                     radii=z.get('radii')))
    if not quiet:
        for r in rows:
            print(f"  {r['table']:10s} {r['status']:6s} {str(r.get('note', ''))[:70]}")
        print(f"  {'Gaia DR3':10s} {g.get('status', '?'):6s} "
              f"{str(g.get('note', ''))[:70]}")
    return rows, g, z
