# -*- coding: utf-8 -*-
"""过门：把候选打到已知星表上，回答"这颗是不是新的"。

两条腿：
  · local  —— 本地 parquet（ASAS-SN 687,695 行，5 ms 查询）
  · mirror —— VizieR 中国镜像 asu-tsv，按天区一次拉整片

★ 为什么 ASAS-SN 必须走本地（C7 实测）：
    II/366/catv2021 经镜像返回 HTTP 200 但 **0 字节**（同一时刻 VSX 返 57,490,542 B）。
    gate_area.py 把 0 字节当"无数据"继续跑 ⇒ 静默少一张表，命中率永久偏低。

★ 表行数校验：每张表有 min_rows，低于它就记 GATE_TABLE_ERR 并在 UI 上报红，
   绝不当成"无命中"（门 6）。

★ parse_asu 全项目只有这一份实现（原先 gate_area.py 与 gate_local.py 各有一份，
   改一处忘另一处，是典型"改了没效果"）。
"""
from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import contracts as K

AREA_DIR = K.GATE_AREA


# ══════════════════════════════════════════════════════════════════
# asu-tsv 解析（唯一实现）
# ══════════════════════════════════════════════════════════════════
def parse_asu(path):
    """asu-tsv：若干 # 注释行、一行表头、一行单位、一行 ---、然后数据。"""
    rows, header, started = [], None, False
    p = Path(path)
    if not p.exists():
        return None
    with open(p, encoding='utf-8', errors='replace') as fh:
        for line in fh:
            line = line.rstrip('\n')
            if not line.strip() or line.startswith('#'):
                continue
            if header is None:
                header = [h.strip() for h in line.split('\t')]
                continue
            if set(line.replace(' ', '')) <= set('-|+\t'):
                started = True
                continue
            if not started:
                continue
            rows.append([c.strip() for c in line.split('\t')])
    if not header or not rows:
        return None
    w = len(header)
    rows = [r[:w] + [''] * (w - len(r)) for r in rows]
    return pd.DataFrame(rows, columns=header)


def pick_radec(df):
    """自动找坐标列。不同 VizieR 表列名不一样。"""
    cols = list(df.columns)
    up = {c: c.upper() for c in cols}
    rac = next((c for c in cols if up[c] in
                ('RAJ2000', 'RA_ICRS', 'RADEG', 'RA', '_RAJ2000')), None)
    dec = next((c for c in cols if up[c] in
                ('DEJ2000', 'DE_ICRS', 'DEDEG', 'DEC', '_DEJ2000', 'DE_ICRC')), None)
    if rac is None:
        rac = next((c for c in cols if up[c].startswith('RA')), None)
    if dec is None:
        dec = next((c for c in cols if up[c].startswith('DE')), None)
    return rac, dec


# ★ 列名探测：不要取「第一列」当名字 —— VizieR 表第一列几乎都是 OID。

NAME_COLS = ('Name', 'name', 'NAME', 'ASASSN-V', 'CRTS', 'TIC', 'ID', 'OID')
PER_COLS = ('Period', 'Per', 'P', 'period', 'P1')
TYPE_COLS = ('Type', 'type', 'Otype', 'Class', 'Type_')


def pick_col(df, candidates, exclude=()):
    cols = list(df.columns)
    for c in candidates:
        if c in cols and c not in exclude:
            return c
    return None


def pick_meta_cols(df, t=None):
    """→ (name_col, period_col, type_col)。local 表用配置，mirror 表自动探测。

    VSX 的 Period **单位是天** —— 已用已知类型标定：
    RRAB 中位 0.5457 d = 13.1 h、DSCT 0.0885 d = 2.1 h、BLAP 0.0244 d = 35 min，全部合理。
    """
    if t is not None and t.source == 'local':
        return (t.name_col or None, t.period_col or None, None)
    nc = pick_col(df, NAME_COLS)
    pc = pick_col(df, PER_COLS, exclude=(nc,))
    tc = pick_col(df, TYPE_COLS, exclude=(nc, pc))
    return nc, pc, tc


# ══════════════════════════════════════════════════════════════════
def is_valid_asu(path):
    r"""这个 asu-tsv 文件是真的数据，还是错误页？

    ★ **正向校验，不用黑名单**。China-VO 后端掉线时回的是 **HTTP 200 +
    `Postgres connect error`**（774 B，开头是 `{\html {\head`）—— 花括号，不是尖括号。
    原来的判据只找 `<!DOCTYPE` / `<html>`，直接漏过，于是那份 774 B 的报错被
    `status='ok'` 写盘；更糟的是它 > 200 B，下次进来走 `cached` 分支，

    正常 asu-tsv 的头几行必然带 `VizieR Astronomical Server`，认这个就行。
    """
    p = Path(path)
    try:
        head = p.read_bytes()[:600]
    except OSError:
        return False
    return b'VizieR Astronomical Server' in head


def fetch_mirror(t, force=False, timeout=180):
    """按天区拉一张 VizieR 表到本地 tsv。返回 (path, status, n_bytes)。"""
    dst = AREA_DIR / f'{t.tag}.tsv'
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not force and is_valid_asu(dst):
        return dst, 'cached', dst.stat().st_size
    url = (f'{K.ASU_MIRROR}?-source={t.table}'
           f'&-c={K.AREA_RA}%20{K.AREA_DEC}&-c.rs={K.AREA_RS}'
           f'&-out.max=unlimited')
    for attempt in range(3):
        subprocess.run(['curl.exe', '-sS', '-L', '--max-time', str(timeout),
                        '-o', str(dst), url], capture_output=True)
        if dst.exists() and is_valid_asu(dst):
            return dst, 'ok', dst.stat().st_size
        time.sleep(3)
    return dst, 'fail', dst.stat().st_size if dst.exists() else 0


def load_table(t, force=False):
    """→ dict(tag, status, note, n, arrs=(ra,dec,idx), name, period, vtype)"""
    if t.source == 'local':
        p = K.TABDIR / t.local
        if not p.exists():
            return dict(tag=t.tag, status='ERR', note=f'本地缺 {t.local}', n=0)
        df = pd.read_parquet(p)
        if t.ra_col not in df.columns or t.dec_col not in df.columns:
            return dict(tag=t.tag, status='ERR', note='缺坐标列', n=0)
        A = pd.to_numeric(df[t.ra_col], errors='coerce').to_numpy(float)
        D = pd.to_numeric(df[t.dec_col], errors='coerce').to_numpy(float)
        ok = np.isfinite(A) & np.isfinite(D)
        idx = np.where(ok)[0]
        nc, pc, tc = pick_meta_cols(df, t)
        nm = df[nc].astype(str).to_numpy() if nc else np.array([''] * len(df))
        per = (pd.to_numeric(df[pc], errors='coerce').to_numpy(float)
               if pc else np.full(len(df), np.nan))
        vt = df[tc].astype(str).to_numpy() if tc else np.array([''] * len(df))
        good = len(idx) >= t.min_rows
        return dict(tag=t.tag, status='OK' if good else 'ERR',
                    note=f'local {len(idx):,} 行', n=len(idx),
                    arrs=(A[idx], D[idx], idx),
                    name=nm, period=per, vtype=vt)

    dst, st, nb = fetch_mirror(t, force=force)
    df = parse_asu(dst) if nb else None
    if df is None or len(df) == 0:
        return dict(tag=t.tag, status='ERR', note=f'mirror 返回 {nb} B（空/无数据）', n=0)
    rac, dec = pick_radec(df)
    if rac is None or dec is None:
        return dict(tag=t.tag, status='ERR',
                    note=f'找不到坐标列 {list(df.columns)[:4]}', n=0)
    A = pd.to_numeric(df[rac], errors='coerce').to_numpy(float)
    D = pd.to_numeric(df[dec], errors='coerce').to_numpy(float)
    ok = np.isfinite(A) & np.isfinite(D)
    idx = np.where(ok)[0]
    nc, pc, tc = pick_meta_cols(df, t)
    nm = df[nc].astype(str).to_numpy() if nc else np.array([''] * len(df))
    per = (pd.to_numeric(df[pc], errors='coerce').to_numpy(float)
           if pc else np.full(len(df), np.nan))
    vt = df[tc].astype(str).to_numpy() if tc else np.array([''] * len(df))
    good = len(idx) >= t.min_rows
    cols = f' name={nc} per={pc} type={tc}' if nc or pc or tc else ''
    return dict(tag=t.tag, status='OK' if good else 'ERR',
                note=f'mirror {len(idx):,} 行 / {nb:,} B{cols}', n=len(idx),
                arrs=(A[idx], D[idx], idx), name=nm, period=per, vtype=vt)


def _xyz(ra, dec):
    r, d = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)])


def match_df_multi(df, radius_arcsec=None, force=False, verbose=True):
    """给一个含 ra/dec 列的 DataFrame，返回 (hits_rows, table_status)。

    hits_rows: list[dict(stamp, star_id, table_tag, name, sep_arcsec, period_d)]
    """
    rad = radius_arcsec if radius_arcsec is not None else K.MATCH_RAD_ARCSEC
    chord = 2 * np.sin(np.radians(rad / 3600.0) / 2)

    ra = df['ra'].to_numpy(float)
    dec = df['dec'].to_numpy(float)
    valid = np.isfinite(ra) & np.isfinite(dec)
    Cxyz = np.zeros((len(df), 3))
    Cxyz[valid] = _xyz(ra[valid], dec[valid])

    hits, status = [], []
    for t in K.GATE_TABLES:
        res = load_table(t, force=force)
        status.append(dict(table_tag=t.tag, status=res['status'],
                           n_rows=res.get('n', 0), note=res.get('note', '')))
        if verbose:
            flag = '✓' if res['status'] == 'OK' else '✗'
            print(f'  {flag} {t.tag:<14} {res.get("note","")}')
        if res['status'] != 'OK' or not valid.any():
            continue
        A, D, idx = res['arrs']
        tree = cKDTree(_xyz(A, D))
        dist, near = tree.query(Cxyz[valid], k=1, distance_upper_bound=chord)
        m = np.isfinite(dist)
        if not m.any():
            continue
        ci = np.where(valid)[0][m]
        for q, ni, dd in zip(ci, near[m], dist[m]):
            sep = 2 * np.degrees(np.arcsin(min(dd / 2, 1.0))) * 3600.0
            row = df.iloc[int(q)]
            rj = int(idx[int(ni)])
            per = (float(res['period'][rj])
                   if res['period'] is not None and np.isfinite(res['period'][rj])
                   else None)
            nm = str(res['name'][rj])[:42] if rj < len(res['name']) else ''
            vt = str(res['vtype'][rj])[:24] if rj < len(res['vtype']) else ''
            hits.append(dict(stamp=str(row.get('stamp', '')),
                             star_id=int(row.get('star_id', -1)),
                             table_tag=t.tag, name=nm,
                             sep_arcsec=round(float(sep), 3),
                             period_d=per, var_type=vt))
    return hits, status


def run(df, cfg_hash, c, radius_arcsec=None, force=False, verbose=True):
    """过门主入口：写 gate + gate_status 表。返回 (hits_df, status_df)。"""
    from . import db
    if verbose:
        print(f'过门 {len(df):,} 颗候选，半径 {radius_arcsec or K.MATCH_RAD_ARCSEC}″')
    hits, status = match_df_multi(df, radius_arcsec, force, verbose)
    for h in hits:
        h['cfg_hash'] = cfg_hash
    for s in status:
        s['cfg_hash'] = cfg_hash
    if c is not None:
        db.write_gate(hits, c)
        db.write_gate_status(status, c)
    hd = pd.DataFrame(hits) if hits else pd.DataFrame(
        columns=['stamp', 'star_id', 'table_tag', 'name', 'sep_arcsec', 'period_d'])
    sd = pd.DataFrame(status)
    if verbose:
        n_err = int((sd.status != 'OK').sum()) if len(sd) else 0
        print(f'\n命中 {len(hd)} 条，涉及 {hd.star_id.nunique() if len(hd) else 0} 颗；'
              f'表异常 {n_err} 张'
              + ('  ⚠ 见 gate_status' if n_err else ''))
    return hd, sd
