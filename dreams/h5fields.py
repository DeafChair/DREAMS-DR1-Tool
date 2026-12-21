# -*- coding: utf-8 -*-
"""h5 字段名解析层：规范化 + 别名候选 + 启动自证。

为什么要有这一层
----------------
全量是 3,904 个 z + 3,904 个 r + 6,177 个 cat。读取层原本是硬编码：

    base['flux_base']、img['mjd']、d['sigma_phot']

只要有一个 stamp 把字段改名（哪怕是 `flux_base` → `fluxbase`、`star_id` → `starid`），
整块就会 KeyError 崩在批量中途，而且是第 3,000 块的时候崩。

这一层把「字段名」从代码里挪到一张别名表，并保证两件事：
  1. 在场就找得到（`find_field` / `need_field`）
  2. **找不到时立刻说清楚实际有什么**（异常里带该表的字段全名单）

于是 CMD 面板在 DREAMS DR1 上 100% 走 unavailable 分支 —— 它没崩，但静默地一直没用。
所以这里的兜底不是「给个默认值继续跑」，是「要么认出真名，要么喊出来」。

别名表怎么来的
--------------
五个文件字段完全一致，所以别名列表里除实测名以外的项都是「防御性预留」，不是猜测命中：

    baseline   star_id x y flux_base ferr_base bg_base berr_base chi2_base
    catalog    star_id ra dec x y mag merr
    image      image_id image_name mjd fwhm sky qirr stddev airmass
               chi2_subt sigma_subt npix_subt dsecxmin dsecxmax dsecymin dsecymax flag
    lightcurve image_id flux ferr bg ebg chi2_phot sigma_phot npix_phot

★ 注意 catalog 的 `mag/merr` 是**裸名**（没有 r_/z_ 前缀，因为每个波段文件各存自己那一组）。
★ 注意 baseline 与 catalog 都有 `x/y`，所以别名匹配**必须按表进行**，不许跨表查。

用法
----
    from dreams import h5fields as F

    env = F.resolve(f, label=stamp)        # 一次解析，之后全用 env
    sid = env['baseline']['star_id']       # -> 'star_id'
    base[sid]                              # 不再出现硬编码

    # 可选字段（缺了就用兜底，但要显式写出兜底值）
    key = F.find_field(arr, 'npix_phot')
    npix = arr[key] if key else np.full(len(arr), 999.0)

    # 必需字段（缺了就炸，炸得带上下文）
    key = F.need_field(arr, 'flux_base', table='baseline')
"""
from __future__ import annotations

import re

import numpy as np

__all__ = [
    'norm', 'field_map', 'find_field', 'need_field',
    'resolve', 'report', 'UnresolvedField', 'ALIASES', 'TABLES',
]


class UnresolvedField(KeyError):
    """必需字段在表里找不到。异常信息带该表实际字段全名单，便于立刻定位改名。"""


def norm(name):
    """规范化字段名：去掉除字母数字外的全部字符并转小写。

    于是 `flux_base` / `FluxBase` / `flux base` / `FLUX_BASE` 都塌成 `fluxbase`。
    """
    return re.sub(r'[^a-z0-9]', '', str(name).strip().lower())


def _names_of(arr_or_dtype):
    dt = getattr(arr_or_dtype, 'dtype', arr_or_dtype)
    return list(getattr(dt, 'names', None) or ())


def field_map(arr_or_dtype):
    """规范化名 -> 原名字典。同名规范化冲突时保留最先出现的那个。"""
    out = {}
    for n in _names_of(arr_or_dtype):
        out.setdefault(norm(n), n)
    return out


# ── 别名表：键是语义名，值按「最可能命中」排序 ───────────────────────────
# 第一项永远是实测名。其余是防御性预留（换版本 / 换波段 / 换打包方式时可能遇到）。
ALIASES = {
    'baseline': {
        'star_id':   ('star_id', 'starid', 'internal_id', 'id'),
        'x':         ('x', 'x_pix', 'x_pixel', 'xpos'),
        'y':         ('y', 'y_pix', 'y_pixel', 'ypos'),
        'flux_base': ('flux_base', 'fluxbase', 'base_flux', 'baseflux'),
        'ferr_base': ('ferr_base', 'ferrbase', 'base_ferr', 'baseferr'),
        'bg_base':   ('bg_base', 'bgbase', 'base_bg'),
        'berr_base': ('berr_base', 'berrbase', 'base_berr'),
    },
    'catalog': {
        'star_id': ('star_id', 'starid', 'internal_id', 'id'),
        'ra':      ('ra', 'ra_deg', 'radeg', 'raj2000', 'ra_j2000', 'ra2000',
                    'ra_icrs', 'ra_deg_icrs'),
        'dec':     ('dec', 'dec_deg', 'decdeg', 'dej2000', 'dec_j2000', 'dec2000',
                    'dec_icrs', 'dec_deg_icrs'),
        'x':       ('x', 'x_pix', 'x_pixel', 'xpos'),
        'y':       ('y', 'y_pix', 'y_pixel', 'ypos'),
        # ★ 裸 mag/merr 是 DREAMS 实测名。别的产品线会给 r_mag / zmag / mag_r 之类，

        'mag':     ('mag', 'magnitude'),
        'merr':    ('merr', 'mag_err', 'magerr', 'e_mag', 'emag'),
    },
    'image': {
        'image_id':   ('image_id', 'imageid', 'frame_id', 'id'),
        'image_name': ('image_name', 'imagename', 'name'),
        'mjd':        ('mjd', 'mjd_obs', 'mjdate', 't_mjd'),
        'fwhm':       ('fwhm', 'psf_fwhm', 'fwhm_pix'),
        'airmass':    ('airmass', 'air_mass', 'am'),
        'sky':        ('sky', 'skybg', 'sky_bg'),
        'qirr':       ('qirr', 'q_irr'),
        'stddev':     ('stddev', 'std_dev'),
        'chi2_subt':  ('chi2_subt', 'chi2subt', 'chisq_subt'),
        'sigma_subt': ('sigma_subt', 'sigmasubt', 'sigma_sub'),
        'npix_subt':  ('npix_subt', 'npixsubt', 'npix_sub'),
        'flag':       ('flag', 'flags', 'img_flag', 'quality_flag'),
    },
    'lightcurve': {
        'image_id':   ('image_id', 'imageid', 'frame_id', 'id'),
        'flux':       ('flux', 'flux_diff', 'diff_flux', 'fluxdiff'),
        'ferr':       ('ferr', 'flux_error', 'flux_err', 'fluxerr', 'e_flux'),
        'bg':         ('bg', 'background'),
        'ebg':        ('ebg', 'background_error', 'berr', 'bg_err'),
        'chi2_phot':  ('chi2_phot', 'chi2phot', 'chisq_phot'),
        'sigma_phot': ('sigma_phot', 'sigmaphot', 'sigma_psf'),
        'npix_phot':  ('npix_phot', 'npixphot', 'npix'),
    },
}

TABLES = tuple(ALIASES)


def find_field(arr_or_dtype, semantic, table=None):
    """在该表里找语义字段的实际名；找不到返回 None（不炸）。

    `semantic` 可以是 ALIASES 里的键，也可以直接给一串候选名。
    `table` 给了就先查 ALIASES[semantic]，否则把 semantic 当候选列表用。
    """
    m = field_map(arr_or_dtype)
    if table is not None and semantic in ALIASES.get(table, {}):
        # ALIASES 里的第一项就是实测名；命中即返回，保证与硬编码时代完全等价
        for cand in ALIASES[table][semantic]:
            hit = m.get(norm(cand))
            if hit is not None:
                return hit
        return None
    cands = (semantic,) if isinstance(semantic, str) else tuple(semantic)
    for cand in cands:
        hit = m.get(norm(cand))
        if hit is not None:
            return hit
    return None


def need_field(arr_or_dtype, semantic, table=None, what=''):
    """必需字段；找不到抛 UnresolvedField，异常里带该表实际字段全名单。"""
    hit = find_field(arr_or_dtype, semantic, table=table)
    if hit is not None:
        return hit
    actual = _names_of(arr_or_dtype)
    label = f'{table}.' if table else ''
    raise UnresolvedField(
        f'缺必需字段 {label}{semantic}{"（" + what + "）" if what else ""}。'
        f'该表实际字段名：{actual}。'
        f'若 DREAMS 改了列名，把它加进 dreams/h5fields.py 的 ALIASES —— '
        f'不要在这里就地写死别名。'
    )


def resolve(h5file, label='', star_id=None):
    """解析一个已打开的块 h5，返回 {表名: {语义名: 实际字段名}}。

    一次解析，之后所有读取走返回的 dict —— 避免每个 dataset 重复扫 dtype。
    缺可选字段时其值为 None（调用方自己给兜底），缺必需字段时立刻抛。

      旧实现无条件 `list(h5file['lightcurve'].keys())` —— 远程 h5 上这一句会把
      18,252 个 star_* 成员全枚举一遍，按 128 KB/次 Range 算约 1,500 次请求、
      600 s，最后 NADC 直接 403。**这就是"单独取数很慢/被限流"的真正原因，
      不是块大小太小**（块大小只影响单次请求量，枚举才是请求次数的来源）。
      `star_id` 给定时按名取 `lightcurve/star_<id>`，只走 B-tree，不枚举。
      不传 star_id 时保持旧行为（本地文件/自检用，代价可接受）。
    """
    env = {}
    for table in TABLES:
        node = table + '/data' if table != 'lightcurve' else 'lightcurve'
        if node not in h5file:
            env[table] = None
            continue
        if table == 'lightcurve':
            key = f'lightcurve/star_{int(star_id)}' if star_id is not None else None
            arr = None
            if key is not None:

                #   会走 h5g._path_valid → 读整个 18k link 的 group heap，
                #   实测直接 403（NADC）或 500+ s；直接 __getitem__ 只 7 次
                #   Range / ~10 s（同一颗 D01.N26.0201|2950 实测）。
                try:
                    arr = h5file[key]
                except KeyError:
                    arr = None
            if arr is None:
                keys = list(h5file['lightcurve'].keys())
                if not keys:
                    env[table] = None
                    continue
                # 用第一个 star_* 组定字段名（实测所有组同构）
                arr = h5file[f'lightcurve/{keys[0]}']
        else:
            arr = h5file[node]
        env[table] = {
            sem: find_field(arr, sem, table=table)
            for sem in ALIASES[table]
        }

    env['_bands'] = _metadata_attrs(h5file, label)
    return env


def _metadata_attrs(h5file, label=''):
    out = {}
    if 'metadata' in h5file:
        for k in ('band', 'field_name', 'mag_zero', 'n_stars', 'n_images',
                  'observatory', 'telescope', 'instrument'):
            v = h5file['metadata'].attrs.get(k)
            if v is not None:
                out[k] = v.item() if hasattr(v, 'item') else v
    if label:
        out['label'] = label
    return out


def report(h5file, label='', stream=None):
    """启动自证：把识别结果和原始字段名一起打出来。

    行数不多，但少了它，`find_field` 返回 None 时没人知道是「字段没有」还是「别名漏了」。
    """
    import sys
    out = stream or sys.stdout
    env = resolve(h5file, label=label)
    meta = env.pop('_bands', {})
    head = label or meta.get('field_name') or '?'
    band = meta.get('band', '?')
    print(f'[h5fields] {head} (band={band})', file=out)
    for table in TABLES:
        got = env.get(table)
        if got is None:
            print(f'  {table:<11} <缺>', file=out)
            continue
        node = table + '/data' if table != 'lightcurve' else f'lightcurve/{_first_key(h5file)}'
        actual = _names_of(h5file[node])
        miss = [k for k, v in got.items() if v is None]
        resolved = ', '.join(f'{k}={v}' for k, v in got.items() if v is not None)
        print(f'  {table:<11} {resolved}', file=out)
        print(f'  {"":<11} 原始字段: {actual}', file=out)
        if miss:
            print(f'  {"":<11} ★ 未识别（可选）: {miss}', file=out)
    return env


def _first_key(h5file):
    ks = list(h5file['lightcurve'].keys())
    return ks[0] if ks else ''


def require_block(env, table, sem, what=''):
    """从 resolve() 的结果取必需字段名，缺了抛 UnresolvedField（带表名上下文）。"""
    got = env.get(table)
    if not got:
        raise UnresolvedField(f'块里没有 {table} 节点（需要 {sem}）')
    v = got.get(sem)
    if v is None:
        raise UnresolvedField(
            f'缺必需字段 {table}.{sem}{"（" + what + "）" if what else ""}；'
            f'resolve() 已在该表上找不到任何别名。'
        )
    return v


def opt(arr, env, table, sem, default):
    """取可选字段的值，缺了返回 default（标量或同长度数组由调用方决定）。

    存在的意义是把「可选字段的兜底」集中在这里，不在读取层各写一遍 `if xxx in dtype.names`。
    """
    key = (env.get(table) or {}).get(sem)
    if key is None:
        return default
    return arr[key]


def arrays_equal_shape(*arrs):
    """调试用：确认各列长度一致（复合 dtype 切列必然一致，留作断言）。"""
    return len({np.shape(a)[0] for a in arrs}) == 1
