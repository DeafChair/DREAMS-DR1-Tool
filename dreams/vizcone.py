# -*- coding: utf-8 -*-
"""坐标 → 已知星表普查（镜像救急版）：单点、多表、带四态与出处。

════════════════════════════════════════════════════════════════════
════════════════════════════════════════════════════════════════════
哈佛 vizier.cfa.harvard.edu，不带 -source 时：
    read 直接超时 60–100 s。
      I/ 星表象之后、II/ 与 J/ 变星表之前 ⇒ 拿到一堆"命中"却没有一张变星表。）
中国 VO vizier.china-vo.org，不带 -source 时：
    HTTP 200，但返回一份**与半径无关**的固定列表：r=5″/30″/60″ 结果完全相同，
    只有 I/61B、I/71、I/122、I/146、I/171、I/197A 六张星表象 + META、ReadMeObj
    两个伪表。它不是位置查询，是假列表。

⇒ 所以"这个位置有哪些表"只能用两条腿：
   (1) 注册表 REGISTRY 逐张 `-source=` 定向查（本模块主体）
   (2) `keywords()` 用 `-words=` 搜目录（唯一可用的"发现"方式，不能按坐标过滤）

════════════════════════════════════════════════════════════════════
四条硬规矩（都是踩过的）
════════════════════════════════════════════════════════════════════
1. `-c.rs` 的单位由 `-c.u` 决定；本模块一律显式带 `-c.u=arcsec`。
   （contracts.py:578 记过把角分当角秒用的事故。）
2. 正向校验用 `gate.is_valid_asu`：China-VO 后端掉线时回的是
   **HTTP 200 + `Postgres connect error`**（774 B），不是 5xx。
3. **必须校验返回的 `#Name` 与请求的 `-source` 一致**。VizieR 对不存在的子表
   会静默回退到父表（实测 `J/A+A/445/423/cep` → `#Name: J/A+A/445/423`），
   而且表号写错时可能返回**另一张完全无关的表**还照样给数据：
     `J/ApJS/255/6`  实际是「TESS 暖木星」，不是 ASAS-SN 3
     `J/AcA/60/1`    实际是「LMC δ Scuti」，不是 OGLE-III 变星
   不校验就会把别的表当成"这张表没命中"，比报错更危险。
4. 失败标 `ERR` / `TRUNC` / `WRONG`，**绝不当 `NONE`**（AGENTS.md 铁律 2 / 门 6）。

数据解析不重复造：`gate.parse_asu` 是全项目唯一 asu-tsv 数据解析实现，直接用。
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import contracts as K
from . import gate

# ── 四态 + 两个额外失败态 ──────────────────────────────────────────
HIT = 'HIT'          # 有数据行
NONE = 'NONE'       # 表存在、位置在覆盖内、但这一圈没有源
NOCOV = 'NOCOV'     # 表不存在 / 请求的表号无效（服务器明说 not found）
ERR = 'ERR'         # 网络/服务/解析失败
TRUNC = 'TRUNC'     # 拿到不完整响应
WRONG = 'WRONG'     # 返回了别的表（#Name 不匹配）——最危险的一种，必须单独标

OK_STATES = (HIT, NONE, NOCOV)
BAD_STATES = (ERR, TRUNC, WRONG)

MIRRORS = {
    'cfa': 'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv',
    'china': 'http://vizier.china-vo.org/viz-bin/asu-tsv',
}

UA = 'Mozilla/5.0 (DREAMS position lookup)'


# ══════════════════════════════════════════════════════════════════
# 注册表
# ══════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class Cat:
    """一张要查的表。

    group:  'variable' 变星 / 'identity' 身份测光 / 'local' 本地 parquet
    source: VizieR 表号；local 表填 ''
    table:  local parquet 文件名（source_type='local' 时用）
    note:   人读的说明，会进报告
    """
    key: str
    label: str
    source: str = ''
    group: str = 'variable'
    note: str = ''
    local: str = ''
    radius: float | None = None      # None ⇒ 用命令行 --radius
    # 覆盖范围（local 表用；度）。None ⇒ 认为全天覆盖
    cov: tuple | None = None


def _registry() -> list[Cat]:
    """注册表。

    ★ 只收**本地实测能返回 #Name 且 #Name 与请求一致**的表。
    """
    cats: list[Cat] = []

    # ---- 本地 parquet（离线优先，最快最准；不在覆盖内则 NOCOV）----
    cats += [
        Cat('OGLE-local', 'OGLE-IV 变星（本地 parquet）', group='variable',
            local='ogle_ocvs2.parquet',
            note='银心天区；OGLE 周期下限 74.8 min，是 P<75min 密近双星的采样墙'),
        Cat('ASASSN-local', 'ASAS-SN 变星（本地 parquet）', group='variable',
            local='asassn.parquet',
            note='全天覆盖，687,695 行'),

        Cat('VVV-RRab', 'VVV RRab（Zoccali+2024，本地 parquet）', group='variable',
            local='vvv_rrab_zoccali.parquet',
            note='VVV 银心 RRab 16,488 颗（人工核过）；J/A+A/689/A240'),
        Cat('VIVACE', 'VVV VIRAC2 变星分类（Molnar+2022，本地 parquet）',
            group='variable', local='vivace.parquet',
            note='本天区 36 万颗；Class=RRab/RRcd/CEP/T2CEP/LPV/EA-EB/EW/Ell；'
                 'Prob 是分类置信度，不是变星概率；J/MNRAS/509/2566'),
    ]
    # 覆盖范围不写死：local 表用数据自身的 bbox 判断，避免凭记忆编范围

    # ---- 变星总表 ----
    cats += [
        Cat('VSX', 'VSX 变星总表', 'B/vsx/vsx', 'variable',
            note='AAVSO 汇总表，四万多条命名变星；命中即"已知"'),
        Cat('GCVS5', 'GCVS 5（总表）', 'B/gcvs/gcvs_cat', 'variable',
            note='Samus+ 2007-2017'),
        Cat('GaiaDR3-var', 'Gaia DR3 变星摘要', 'I/358/varisum', 'variable',
            note='含 best_class / 分类，2022'),
        Cat('GaiaDR3-varcls', 'Gaia DR3 变星分类', 'I/358/vclassre', 'variable',
            note='分类结果表；同一源可能只在这张表'),
    ]

    # ---- 时域巡天 ----
    cats += [
        Cat('ZTF-var', 'ZTF 周期变星', 'J/ApJS/249/18', 'variable',
            note='Chen+2020，g/r 两波段，P 从 6 min 起'),
        Cat('ATLAS-var', 'ATLAS 变星', 'J/AJ/156/241/table4', 'variable',
            note='Heinze+2018，全天，c/o 两滤光片'),
        Cat('ASASSN-mirror', 'ASAS-SN 变星（远端交叉核对）', 'II/366/catv2021', 'variable',
            note='本地 parquet 是主；这张只在本地缺文件时兜底'),
        Cat('NSVS', 'NSVS 天点表', 'II/287/skydot', 'variable',
            note='Wozniak+2004，全天，约 1400 万点'),
        Cat('NSVS-red', 'NSVS 红变星', 'J/AJ/128/2965/table4', 'variable',
            note='Williams+2004，红变星（M 型为主）'),
        Cat('NSVS-cls', 'NSVS 自动分类', 'J/AJ/138/466/variables', 'variable',
            note='Hoffman+2009'),
        Cat('LINEAR-RRL', 'LINEAR RR Lyrae', 'J/AJ/146/21/table1', 'variable',
            note='Sesar+2013'),
        Cat('LINEAR-per', 'LINEAR 周期变星', 'J/AJ/146/101/variables', 'variable',
            note='Palaversa+2013，PLV 目录'),
        Cat('MACHO-LMC', 'MACHO 麦哲伦云变星', 'II/247/machovar', 'variable',
            note='只在 LMC/SMC 有意义；银河系位置必 NONE'),
        Cat('OGLE-bulge-pvar', 'OGLE 银心周期变星', 'II/213/pvar', 'variable',
            note='Udalski+1996，银心，P 覆盖到长周期'),
        Cat('OGLE3-Mira', 'OGLE-III 麦哲伦云 Mira', 'J/ApJ/884/20/table1', 'variable',
            note='Bhardwaj+2019，带 PL 关系参数'),
        Cat('CRTS', 'CRTS 变星', 'J/ApJS/213/9/table3', 'variable',
            note='Catalina 巡天，长周期为主'),
        Cat('TESS-var', 'TESS 周期变星', 'J/ApJS/276/57/table5', 'variable',
            note='TESS 全帧图周期变星'),
        Cat('OGLE3-LPV', 'OGLE-III 银心 LPV', 'J/AcA/63/21', 'variable',
            note='Soszynski+2013，银河系 LPV'),
        Cat('OGLE3-DSCT', 'OGLE-III LMC δSct', 'J/AcA/60/1', 'variable',
            note='Poleski+2010；只在 LMC 有意义，M31 必 NONE'),
    ]

    # ---- M31 / M33 本地群专项 ----
    cats += [
        Cat('WeCAPP', 'WeCAPP M31 变星', 'J/A+A/445/423/table2', 'variable',
            note='Fliri+2006，Group1-3；Cl=S 是 LPV 里的规则/半规则类'),
        Cat('WeCAPP-cep', 'WeCAPP M31 Cepheid 表', 'J/A+A/445/423/cep', 'variable',
            note='子表；若服务器回退父表会被标 WRONG 而不是当成没命中'),
        Cat('DIRECT-ecl', 'DIRECT M31D 食双星', 'J/AJ/118/346/table1', 'variable',
            note='Kaluzny+1999，M31D 天区（不是整天区，出范围必 NONE）'),
        Cat('DIRECT-cep', 'DIRECT M31D Cepheid', 'J/AJ/118/346/table2', 'variable',
            note='同上表族的 Cepheid 子表'),
        Cat('DIRECT-per', 'DIRECT M31D 其他周期变星', 'J/AJ/118/346/table3', 'variable',
            note='同上表族的周期变星子表'),
        Cat('DIRECT-misc', 'DIRECT M31D 其他变星', 'J/AJ/118/346/table4', 'variable',
            note='同上表族的杂项变星子表'),
        Cat('M33-DIRECT-cep', 'DIRECT M33 Cepheid', 'J/AJ/121/870/table1', 'variable',
            note='Macri+2001，M33 天区'),
        Cat('M33-DIRECT-ecl', 'DIRECT M33 食双星', 'J/AJ/121/870/table2', 'variable',
            note='同上表族'),
        Cat('M33-DIRECT-per', 'DIRECT M33 周期变星', 'J/AJ/121/870/table3', 'variable',
            note='同上表族'),
        Cat('M33-DIRECT-misc', 'DIRECT M33 其他变星', 'J/AJ/121/870/table4', 'variable',
            note='同上表族'),
        Cat('SMC-T2Cep', 'SMC II 型 Cepheid', 'J/AcA/68/89/smc_t2cep', 'variable',
            note='Soszynski+2018，只在 SMC 有意义'),
    ]

    # ---- 过门表（生产链已验证，直接复用 contracts 里的表号）----
    gate_keys = {
        'VSX': 'VSX',
        'Gaia文献': 'Gaia-var-lit',
        'Milliquas': 'Milliquas',
        'ATLAS': 'ATLAS-var',
        'WISE': 'WISE-var',
        'CRTS': 'CRTS',
        'Arevalo分类': 'Arevalo',
        'TESS周期变星': 'TESS-var',
        'g模脉动': 'g-mode',
        '单正弦变星': 'sine-var',
        'QSO-Fu2025': 'QSO-Fu2025',
        'Quaia': 'Quaia',
        'NEWS-QSO': 'NEWS-QSO',
    }
    # 过门表里混着类星体目录：它们是"别把 QSO 当变星"用的，不能算变星命中
    QSO_TAGS = {'Milliquas', 'Quaia', 'NEWS-QSO', 'QSO-Fu2025', 'Arevalo分类'}
    have_src = {c.source for c in cats}
    for t in K.GATE_TABLES:
        if t.source != 'mirror' or not t.table or t.table in have_src:
            continue
        cats.append(Cat(gate_keys.get(t.tag, t.tag), f'{t.tag}（过门表）', t.table,
                        'identity' if t.tag in QSO_TAGS else 'variable',
                        note='contracts.GATE_TABLES 生产用表'))

    # ---- 身份 / 测光（用来确认"这个坐标上到底是什么"）----
    cats += [
        Cat('GaiaDR3', 'Gaia DR3 主表', 'I/355/gaiadr3', 'identity',
            note='G/BP/RP、视差、自行、RUWE'),
        Cat('2MASS', '2MASS 点源', 'II/246/out', 'identity',
            note='J/H/K，亮星与红化判断'),
        Cat('PS1', 'Pan-STARRS DR2', 'II/389/ps1_dr2', 'identity',
            note='grizy 五波段测光'),
        Cat('AllWISE', 'AllWISE', 'II/328/allwise', 'identity',
            note='W1-W4 中红外，AGB 判据'),
        Cat('TIC', 'TESS Input Catalog v8.2', 'IV/39/tic82', 'identity',
            note='Tmag、Teff、logg'),
        Cat('SDSS16', 'SDSS DR16', 'V/154/sdss16', 'identity',
            note='ugriz；M31 天区通常 NONE'),
    ]
    return cats


REGISTRY: list[Cat] = _registry()


# ══════════════════════════════════════════════════════════════════
# 小工具：坐标、角距、语义列
# ══════════════════════════════════════════════════════════════════
def _to_deg(series: pd.Series, hours: bool = False) -> np.ndarray:
    """VizieR 的坐标列可能是十进制度，也可能是 "00 42 52.91" 这种六十进制。

    ★ 六十进制的赤经单位是**小时**，必须 ×15。忘了就会得到 "00 42 52.91 → 0.71°"，
      于是整张表都被判成"圈内 0"（实测 WeCAPP 就是这样假 NONE 的）。
      hours=True 由调用方按 `#Column` 的格式位（A* = 字符串 = 六十进制）传入。
    """
    num = pd.to_numeric(series, errors='coerce').to_numpy(float)
    if np.isfinite(num).all():
        return num
    out = num.copy()
    for i, v in enumerate(series.astype(str).to_numpy()):
        if np.isfinite(out[i]):
            continue
        s = v.strip().replace(':', ' ')
        if not s:
            continue
        parts = s.split()
        try:
            if len(parts) == 3:
                a, b, c = (float(x) for x in parts)
                sign = -1.0 if str(parts[0]).startswith('-') else 1.0
                val = abs(a) + b / 60.0 + c / 3600.0
                if hours:
                    val *= 15.0
                out[i] = sign * val
            elif len(parts) == 2:
                a, b = (float(x) for x in parts)
                out[i] = a + math.copysign(b / 60.0, a)
        except (TypeError, ValueError):
            continue
    return out


def _col_fmt(meta: list[dict], name: str) -> str:
    for c in meta:
        if c.get('name') == name:
            return c.get('fmt', '') or ''
    return ''


def sep_arcsec(ra1, dec1, ra2, dec2):
    """球面角距（角秒）。"""
    r1, d1, r2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    x = (np.sin((d2 - d1) / 2) ** 2
         + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2)
    return 2 * np.degrees(np.arcsin(np.sqrt(np.clip(x, 0, 1)))) * 3600.0


def _col_by_ucd(meta: list[dict], needles, exclude=(), main_only=False) -> str | None:
    """按 ucd 关键词挑列。needles 全部命中才算，exclude 任一命中就排除。

    ★ 必须能排除：`Cl` 的 ucd 是 `meta.code;src.var`，`Ramp`/`Iamp` 的 ucd 是
      `arith.rate;src.var.amplitude` —— 两者都含 `src.var`。不排除就会把
      **振幅当成分类**打印出来（实测把 cl=S 显示成 cl=2.38）。
    """
    hits = []
    for c in meta:
        ucd = (c.get('ucd') or '').lower()
        if not all(n in ucd for n in needles):
            continue
        if any(x in ucd for x in exclude):
            continue
        hits.append(c)
    if not hits:
        return None
    for c in hits:
        if 'meta.main' in (c.get('ucd') or '').lower():
            return c['name']
    return hits[0]['name']


def pick_semantics(df: pd.DataFrame, meta: list[dict]) -> dict:
    """从一张表的列里挑出 名字 / 周期 / 分类 / 振幅。

    优先用 VizieR 的 ucd，没有 ucd 才退回列名猜测。
    """
    cols = list(df.columns)

    def first(pred):
        return next((c for c in cols if pred(c)), None)

    name = (_col_by_ucd(meta, ('meta.id',), exclude=('src.var',), main_only=True)
            or first(lambda c: c.upper() in ('NAME', 'ID', 'MAIN_ID', 'ASASSN-V',
                                             'GAIA', 'SOURCE_ID', 'TIC', 'SEQ'))
            or (cols[0] if cols else None))

    period = (_col_by_ucd(meta, ('time.period',))
              or first(lambda c: c.upper() in ('PER', 'PERIOD', 'P', 'P1', 'BEST_PERIOD')
                       or c.upper().endswith('PER')))
    if period == name:
        period = None

    vclass = (_col_by_ucd(meta, ('src.var',), exclude=('amplitude',))
              or first(lambda c: c.upper() in ('CL', 'TYPE', 'OTYPE', 'CLASS',
                                               'BEST_CLASS', 'VARTYPE', 'MODE')))
    if vclass in (name, period):
        vclass = None

    amp = (_col_by_ucd(meta, ('amplitude',))
           or first(lambda c: 'AMP' in c.upper()))
    if amp in (name, period, vclass):
        amp = None

    return dict(name=name, period=period, vclass=vclass, amp=amp)


# ══════════════════════════════════════════════════════════════════
# 取数
# ══════════════════════════════════════════════════════════════════
def _url(mirror: str, source: str, ra: float, dec: float, radius: float, outmax: int) -> str:
    # -c.rs 单位由 -c.u 指定，这里永远是角秒
    return (f'{mirror}?-source={source}'
            f'&-c={ra:.7f}%20{dec:.7f}'
            f'&-c.rs={radius:g}&-c.u=arcsec'
            f'&-out.max={outmax}')


def _curl(url: str, dst: Path, timeout: int) -> tuple[bool, int]:
    """curl 落盘。返回 (命令是否成功, 字节数)。

    用 curl 而不是 urllib：哈佛在全库查询时会一直挂到对端关连接，
    curl 的 --max-time 能干净地断开并保留已下载部分（便于判 TRUNC）。
    """
    exe = shutil.which('curl.exe') or shutil.which('curl')
    if exe is None:
        return False, 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    proc = subprocess.run([exe, '-sS', '-L', '--max-time', str(timeout),
                           '-A', UA, '-o', str(dst), url], capture_output=True)
    return proc.returncode == 0, (dst.stat().st_size if dst.exists() else 0)


def _meta_from(path: Path) -> dict:
    """只抽块头：#Name / #Title / #Column（数据仍交给 gate.parse_asu）。"""
    blocks: list[dict] = []
    cur = None
    try:
        with open(path, encoding='utf-8', errors='replace') as fh:
            for line in fh:
                line = line.rstrip('\n')
                if line.startswith('#Name:'):
                    cur = dict(name=line.split(':', 1)[1].strip(),
                               title='', columns=[])
                    blocks.append(cur)
                elif line.startswith('#Title:') and cur is not None:
                    cur['title'] = line.split(':', 1)[1].strip()
                elif line.startswith('#Column') and cur is not None:
                    parts = line.split('\t')
                    name = parts[1].strip() if len(parts) > 1 else ''
                    fmt = parts[2].strip().strip('()') if len(parts) > 2 else ''
                    desc = parts[3].strip() if len(parts) > 3 else ''
                    ucd = ''
                    for p in parts[4:]:
                        if 'ucd=' in p:
                            ucd = p.split('ucd=', 1)[1].rstrip(']').strip()
                    cur['columns'].append(dict(name=name, fmt=fmt, desc=desc, ucd=ucd))
                elif line.startswith('#') and ('=' in line) and cur is None:
                    pass
    except OSError:
        pass
    return dict(blocks=blocks)


def _local_lookup(cat: Cat, ra: float, dec: float, radius: float) -> dict:
    """本地 parquet 单点查询。覆盖外返回 NOCOV。"""
    from scipy.spatial import cKDTree

    p = K.TABDIR / cat.local
    if not p.exists():
        return dict(state=ERR, note=f'本地缺 {cat.local}', rows=[], n=0)

    df = pd.read_parquet(p)
    rac, decc = cat_ra_col(df), cat_dec_col(df)
    if rac is None or decc is None:
        return dict(state=ERR, note=f'本地表缺坐标列 {list(df.columns)[:5]}',
                    rows=[], n=0)
    A = pd.to_numeric(df[rac], errors='coerce').to_numpy(float)
    D = pd.to_numeric(df[decc], errors='coerce').to_numpy(float)
    ok = np.isfinite(A) & np.isfinite(D)
    if not ok.any():
        return dict(state=ERR, note='本地表坐标列全 NaN', rows=[], n=0)

    # 覆盖范围：优先用显式 cov，否则用数据自身 bbox（不凭记忆编范围）
    if cat.cov is not None:
        ra0, ra1, dec0, dec1 = cat.cov
    else:
        ra0, ra1 = float(A[ok].min()), float(A[ok].max())
        dec0, dec1 = float(D[ok].min()), float(D[ok].max())
    if not (ra0 <= ra <= ra1 and dec0 <= dec <= dec1):
        return dict(state=NOCOV,
                    note=f'不在覆盖内（表 bbox RA {ra0:.1f}–{ra1:.1f}, '
                         f'Dec {dec0:+.1f}–{dec1:+.1f}）', rows=[], n=0)

    r, d = np.radians(A[ok]), np.radians(D[ok])
    xyz = np.column_stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)])
    tree = cKDTree(xyz)
    r0, d0 = math.radians(ra), math.radians(dec)
    q = np.array([math.cos(d0) * math.cos(r0), math.cos(d0) * math.sin(r0), math.sin(d0)])
    chord = 2 * math.sin(math.radians(radius / 3600.0) / 2)
    idx = tree.query_ball_point(q, chord)
    in_cover = int(ok.sum())
    if not idx:
        dd, _ = tree.query(q, k=1)
        nearest = 2 * math.degrees(math.asin(min(float(dd) / 2, 1.0))) * 3600.0
        return dict(state=NONE,
                    note=f'本地 {in_cover:,} 行，圈内 0（最近邻 {nearest:.1f}″）',
                    rows=[], n=0)

    nc, pc, tc = gate.pick_meta_cols(df)
    in_cover = int(ok.sum())
    rows = []
    for i in sorted(idx, key=lambda j: float(np.dot(xyz[j], q)), reverse=True):
        orig = np.where(ok)[0][i]
        sep = float(sep_arcsec(ra, dec, A[orig], D[orig]))
        rows.append(dict(
            name=str(df[nc].iloc[orig]) if nc else '',
            ra=float(A[orig]), dec=float(D[orig]), sep=sep,
            vclass=str(df[tc].iloc[orig]) if tc else '',
            period=(float(df[pc].iloc[orig]) if pc and pd.notna(df[pc].iloc[orig]) else None),
            amp=None,
            detail='',
        ))
    return dict(state=HIT, note=f'本地 {in_cover:,} 行，圈内 {len(rows)}',
                rows=rows, n=len(rows))


def cat_ra_col(df):
    for c in ('ra', 'RAdeg', 'RAJ2000', 'RA_ICRS', 'RA'):
        if c in df.columns:
            return c
    return gate.pick_radec(df)[0]


def cat_dec_col(df):
    for c in ('dec', 'DEdeg', 'DEJ2000', 'DE_ICRS', 'DEC'):
        if c in df.columns:
            return c
    return gate.pick_radec(df)[1]


def query_one(cat: Cat, ra: float, dec: float, radius: float, mind: Path,
              mirrors: list[str], timeout: int, outmax: int,
              retries: int = 2) -> dict:
    """查一张表。返回 dict(state, note, rows, n, mirror, url, bytes, sec, blocks)。"""
    if cat.local:
        t0 = time.time()
        res = _local_lookup(cat, ra, dec, radius)
        res.update(cat=cat, mirror='local', url='', bytes=0,
                   sec=time.time() - t0, blocks=[], requested=cat.local)
        return res

    if not cat.source:
        return dict(cat=cat, state=ERR, note='既没有 source 也没有 local，注册表写错',
                    rows=[], n=0, mirror='', url='', bytes=0, sec=0.0,
                    blocks=[], requested='')

    rad = radius if cat.radius is None else cat.radius
    last = dict(cat=cat, state=ERR, note='', rows=[], n=0, mirror='', url='', bytes=0,
                sec=0.0, blocks=[], requested=cat.source)
    for attempt in range(retries + 1):
        for mirror in mirrors:
            url = _url(MIRRORS[mirror], cat.source, ra, dec, rad, outmax)
            dst = mind / 'raw' / f'{cat.key}.tsv'
            t0 = time.time()
            ok, nb = _curl(url, dst, timeout)
            sec = time.time() - t0
            last.update(mirror=mirror, url=url, bytes=nb, sec=sec)

            if nb == 0:
                last.update(state=ERR, note=f'{mirror}: 0 B（curl_ok={ok}）')
                continue
            if not gate.is_valid_asu(dst):
                head = ''
                try:
                    head = ' '.join(dst.read_text(encoding='utf-8', errors='replace')
                                    .split())[:120]
                except OSError:
                    pass
                # 截断：curl 因 --max-time 被杀，但已下到 VizieR 头 → TRUNC
                state = TRUNC if 'VizieR Astronomical Server' in head else ERR
                last.update(state=state, note=f'{mirror}: 非 asu 响应 {nb} B {head}')
                continue

            meta = _meta_from(dst)
            names = [b['name'] for b in meta['blocks']]
            # ★ 校验 #Name：VizieR 对**不存在的子表/目录**给出的是"没有 #Name"的短响应
            #   （实测 J/A+A/445/423/zzz_nonexistent → 785 B 无 #Name）。
            #   注意：表号**存在**时服务器一定原样回显，所以 #Name 匹配 ≠ 内容就是你要的
            #   那张表 —— 表号本身可能指向另一篇论文（11-09 文档就是这么标错的：
            #   J/ApJS/255/6 实际是 TESS 暖木星）。#Title 仍要人看一眼。
            match = [n for n in names if n == cat.source]
            if not match:
                prefix = [n for n in names
                          if cat.source.startswith(n + '/') or n.startswith(cat.source)]
                if not names:
                    last.update(state=NOCOV,
                                note=f'{mirror}: 响应里没有 #Name（表号不存在或无法解析）')
                    return last          # 终态，别再换镜像重试
                elif prefix:
                    last.update(state=WRONG,
                                note=f'请求 {cat.source}，服务器回退到 {prefix[-1]}')
                else:
                    last.update(state=WRONG,
                                note=f'请求 {cat.source}，返回 {names}')
                continue

            block = next(b for b in meta['blocks'] if b['name'] == cat.source)
            df = gate.parse_asu(dst)
            if df is None or len(df) == 0:
                last.update(state=NONE, note='表在、无数据行', blocks=meta['blocks'])
                return last

            # ★ out.max 会**静默截掉目标本身**：M31 这种密集场 60″ 内几十颗变星，
            #   out.max=50 时返回的前 50 行里往往没有我们关心的那颗。
            #   一发现打满就自动放大重取（只放大一次，最多 5000 行）。
            if len(df) >= outmax and outmax < 5000:
                bigger = query_one(cat, ra, dec, radius, mind, mirrors, timeout,
                                   min(outmax * 20, 5000), retries=0)
                bigger['note'] = bigger.get('note', '') + f'（out.max {outmax}→{min(outmax*20,5000)}）'
                return bigger

            rac, decc = cat_ra_col(df), cat_dec_col(df)
            if rac is None or decc is None:
                last.update(state=ERR,
                            note=f'找不到坐标列 {list(df.columns)[:6]}')
                return last
            A = _to_deg(df[rac], hours=_col_fmt(block['columns'], rac)[:1].upper() == 'A')
            D = _to_deg(df[decc])
            if np.nanmax(np.abs(A)) > 360:
                last.update(state=ERR,
                            note=f'RA 解析越界（max {np.nanmax(np.abs(A)):.1f}°）'
                                 f'，多半是六十进制/十进制的单位判错')
                return last
            good = np.isfinite(A) & np.isfinite(D)
            if not good.any():
                last.update(state=ERR, note='坐标列解析后全 NaN')
                return last

            sep = sep_arcsec(ra, dec, A[good], D[good])
            keep = sep <= rad
            sem = pick_semantics(df, block['columns'])
            if cat.group != 'variable':
                # 身份/测光表只取名字与坐标：它们的 "amp/period" 是别的物理量
                sem.update(period=None, vclass=None, amp=None)
            rows = []
            sub = df[good].reset_index(drop=True)
            for j in np.where(keep)[0]:
                r = sub.iloc[int(j)]

                def get(col):
                    if not col or col not in r:
                        return ''
                    v = r[col]
                    return '' if pd.isna(v) else str(v).strip()

                def num(col):
                    if not col or col not in r:
                        return None
                    v = pd.to_numeric(pd.Series([r[col]]), errors='coerce').iloc[0]
                    return None if pd.isna(v) else float(v)

                rows.append(dict(
                    name=get(sem['name']), ra=float(A[good][j]), dec=float(D[good][j]),
                    sep=float(sep[j]), vclass=get(sem['vclass']),
                    period=num(sem['period']), amp=num(sem['amp']),
                    detail=json.dumps(
                        {c: ('' if pd.isna(r[c]) else str(r[c]).strip()) for c in df.columns},
                        ensure_ascii=False)[:1200],
                ))
            rows.sort(key=lambda x: x['sep'])
            last.update(state=HIT if rows else NONE,
                        note=f'{len(df):,} 行, 圈内 {len(rows)}'
                             + ('（out.max 已截断，圈内可能还有更多）' if len(df) >= outmax else ''),
                        rows=rows, n=len(rows), blocks=meta['blocks'])
            return last
        if last['state'] in OK_STATES:
            return last
        time.sleep(1.5)
    return last


# ══════════════════════════════════════════════════════════════════
# 发现（关键词）
# ══════════════════════════════════════════════════════════════════
def keywords(words: str, timeout: int = 60) -> tuple[list[tuple[str, str]], str]:
    """`-words=` 关键词搜目录 → [(表号, 标题)]。不能按坐标过滤，只用来找表。"""
    import urllib.parse
    q = urllib.parse.urlencode({'-words': words, '-out.max': '200'})
    url = MIRRORS['cfa'] + '?' + q
    tmp = Path(os.environ.get('TEMP', '.')) / 'vizcone_kw.tsv'
    ok, nb = _curl(url, tmp, timeout)
    if not nb or not gate.is_valid_asu(tmp):
        return [], f'关键词搜索失败（{nb} B）'
    pairs, cur = [], None
    for line in tmp.read_text(encoding='utf-8', errors='replace').splitlines():
        if line.startswith('#Name:'):
            cur = line.split(':', 1)[1].strip()
        elif line.startswith('#Title:') and cur:
            pairs.append((cur, line.split(':', 1)[1].strip()))
            cur = None
    return pairs, ''


# ══════════════════════════════════════════════════════════════════
# 主流程
# ══════════════════════════════════════════════════════════════════
def run(ra: float, dec: float, radius: float = 60.0, groups=('variable', 'identity'),
        outdir: Path | None = None, timeout: int = 45, outmax: int = 50,
        workers: int = 4, only: list[str] | None = None,
        mirrors: list[str] | None = None, verbose: bool = True) -> dict:
    """单点普查。返回 dict(meta, results, hits)。"""
    if outdir is None:
        tag = f'{ra:07.3f}_{dec:+07.3f}'.replace('.', 'p')
        outdir = K.ROOT / 'output' / f'position_{tag}_{_dt.datetime.now():%Y%m%d_%H%M%S}'
    outdir = Path(outdir)
    (outdir / 'raw').mkdir(parents=True, exist_ok=True)

    mirrors = mirrors or ['cfa', 'china']
    cats = [c for c in REGISTRY if c.group in groups or c.group == 'local' and 'variable' in groups]
    if only:
        want = {s.lower() for s in only}
        cats = [c for c in cats if c.key.lower() in want or c.source.lower() in want]

    if verbose:
        print(f'位置 RA={ra:.7f} Dec={dec:+.7f}  半径 {radius:g}″  表 {len(cats)} 张  '
              f'workers={workers}', flush=True)

    results = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(query_one, c, ra, dec, radius, outdir, mirrors,
                          timeout, outmax): c for c in cats}
        for f in as_completed(futs):
            res = f.result()
            results.append(res)
            if verbose:
                mark = res['state'] if res['state'] in OK_STATES else f"⚠{res['state']}"
                print(f"  {mark:6s} {res['cat'].key:16s} {res.get('note', '')[:70]}",
                      flush=True)
    results.sort(key=lambda r: (r['cat'].group != 'variable', r['cat'].key))

    hits = []
    for r in results:
        for row in r['rows']:
            hits.append(dict(group=r['cat'].group, cat=r['cat'].key,
                             label=r['cat'].label, source=r['cat'].source,
                             mirror=r['mirror'], **row))
    hits.sort(key=lambda h: (h['group'] != 'variable', h['sep']))

    meta = dict(
        ra=ra, dec=dec, radius_arcsec=radius, created=_dt.datetime.now().isoformat(timespec='seconds'),
        mirrors=mirrors, groups=list(groups),
        n_tables=len(results),
        states={s: sum(1 for r in results if r['state'] == s)
                for s in (HIT, NONE, NOCOV, ERR, TRUNC, WRONG)},
        outdir=str(outdir),
    )
    _write_outputs(outdir, meta, results, hits)
    return dict(meta=meta, results=results, hits=hits, outdir=outdir)


def _write_outputs(outdir: Path, meta: dict, results: list[dict], hits: list[dict]):
    # 1) 命中长表（raw 里有 tab，不写进 tsv；原始行在 raw/<key>.tsv）
    if hits:
        pd.DataFrame(hits).drop(columns=['raw'], errors='ignore').to_csv(
            outdir / 'hits.tsv', sep='\t', index=False, encoding='utf-8')
    else:
        (outdir / 'hits.tsv').write_text('', encoding='utf-8')

    # 2) manifest：每条查询的 URL / 状态 / 字节 / 耗时（出处可复查）
    man = dict(meta=meta, queries=[
        dict(key=r['cat'].key, label=r['cat'].label, source=r['cat'].source,
             group=r['cat'].group, state=r['state'], note=r.get('note', ''),
             mirror=r['mirror'], url=r['url'], bytes=r['bytes'],
             sec=round(r['sec'], 2), n_hit=r['n'])
        for r in results])
    (outdir / 'manifest.json').write_text(
        json.dumps(man, indent=2, ensure_ascii=False), encoding='utf-8')

    # 3) 报告
    (outdir / 'report.md').write_text(_report(meta, results, hits), encoding='utf-8')


def _fmt(v, nd=3):
    return '—' if v is None or v == '' else (f'{v:.{nd}f}' if isinstance(v, float) else str(v))


def _report(meta: dict, results: list[dict], hits: list[dict]) -> str:
    L = []
    L.append(f"# 位置普查  RA={meta['ra']:.6f}  Dec={meta['dec']:+.6f}\n")
    L.append(f"- 半径 **{meta['radius_arcsec']:g}″**，{meta['n_tables']} 张表，"
             f"镜像 {', '.join(meta['mirrors'])}")
    L.append(f"- 生成 {meta['created']}")
    st = meta['states']
    L.append(f"- 状态账：HIT {st[HIT]} / NONE {st[NONE]} / NOCOV {st[NOCOV]} / "
             f"ERR {st[ERR]} / TRUNC {st[TRUNC]} / WRONG {st[WRONG]}\n")

    L.append('## 一、圈内已知变星（按角距）\n')
    var = [h for h in hits if h['group'] == 'variable']
    if var:
        L.append('| 角距″ | 表 | 名称 | 分类 | 周期(d) | 振幅 |')
        L.append('|---:|---|---|---|---:|---:|')
        for h in var:
            L.append(f"| {h['sep']:.2f} | {h['label']} | {h['name'] or '—'} | "
                     f"{h['vclass'] or '—'} | {_fmt(h['period'])} | {_fmt(h['amp'], 2)} |")
    else:
        L.append('_圈内没有任何变星表命中。_')

    ident = [h for h in hits if h['group'] == 'identity']
    L.append('\n## 二、身份 / 测光对应体（按角距）\n')
    if ident:
        L.append('| 角距″ | 表 | 名称 |')
        L.append('|---:|---|---|')
        for h in ident[:30]:
            L.append(f"| {h['sep']:.2f} | {h['label']} | {h['name'] or '—'} |")
        if len(ident) > 30:
            L.append(f'\n_其余 {len(ident) - 30} 条见 hits.tsv_')
    else:
        L.append('_身份表也没有命中。_')

    L.append('\n## 三、逐表状态\n')
    L.append('| 表 | 组 | 状态 | 命中 | 镜像 | 耗时s | 备注 |')
    L.append('|---|---|---|---:|---|---:|---|')
    for r in results:
        flag = r['state'] if r['state'] in OK_STATES else f"**{r['state']}**"
        L.append(f"| {r['cat'].key} | {r['cat'].group} | {flag} | {r['n']} | "
                 f"{r['mirror']} | {r['sec']:.1f} | {r.get('note', '')} |")

    bad = [r for r in results if r['state'] in BAD_STATES]
    if bad:
        L.append('\n## 四、失败明细（这些**没有**被当成"无命中"）\n')
        for r in bad:
            L.append(f"- **{r['cat'].key}** `{r['cat'].source or r['cat'].local}` "
                     f"→ {r['state']}：{r.get('note', '')}")
            if r['url']:
                L.append(f"  - `{r['url']}`")
    return '\n'.join(L) + '\n'
