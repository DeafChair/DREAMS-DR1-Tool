"""按 HTTP Range 直接读远程 h5，只下需要的那几十 KB —— 出图不必再下整块 500 MB。

DREAMS 的块 h5 结构是 `lightcurve/star_<id>`，一颗星一个 dataset，
所以「取一颗星的光变」本来只需要读一个 dataset 的 4 个 chunk。
整块下载（500 MB）是为了挖矿（要全部星），出图只需要 1–2 颗。

用法：
    from dreams import remoteh5
    with remoteh5.open_block(url, size) as f:
        lc = remoteh5.star_curve(f, 12073)

NADC 会 429 限流，所以所有请求走统一的退避器（429 停 600 s 再试）。
"""
from __future__ import annotations

import atexit
import http.client
import io
import os
import ssl
import threading
import time
from collections import OrderedDict
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

CHUNK = 128 << 10        # 128 KB 一块。
# ★ 这个值不能调大：h5py 远程读是"少量位置、每处几 KB"的随机小读，
#   块设成 2 MB 时实测 218 次请求白下 457 MB（整块 495 MB，等于没省）；
#   128 KB 时同一件事只下 1.2–3 MB。省的不是带宽策略，是这个常数。
# 实测 NADC 的 429 是"请求频率窗"而不是长封禁：停手约 20–60 s 就恢复。
# 但一旦并发就整片 429，所以这里强制串行 + 最小间隔。
_RETRY_429_SLEEP = int(os.environ.get('DREAMS_429_SLEEP', '45'))
_MIN_INTERVAL = float(os.environ.get('DREAMS_HTTP_INTERVAL', '0.4'))

#   核验是单发交互：429 时就该立刻退回等人，而不是 45s×4 次 range × 7 次 open
#   × 5 次整段重试空转二十多分钟、一行判据都没做。verify_target.py 在导入本模块
#   之前把 DREAMS_429_FAIL_FAST 置 1；pipeline 不置，仍走退避（主线是长跑，
#   退避重试是对的，两种场景不该共用一套策略）。
FAIL_FAST_429 = os.environ.get('DREAMS_429_FAIL_FAST', '0') == '1'


class RateLimited(RuntimeError):
    pass


class HttpRange(io.RawIOBase):
    """只读、可 seek 的 HTTP Range 文件对象，供 h5py 的 fileobj driver 用。"""

    def __init__(self, url, size, block=CHUNK, timeout=120, verbose=False):
        super().__init__()
        self.url = url
        self.size = int(size)
        self.block = int(block)
        self.timeout = timeout
        self.verbose = verbose
        self.pos = 0
        self._cache = {}          # 块号 -> bytes
        self.n_bytes = 0          # 实际下载量，用于报账
        self.n_req = 0

        # 一颗星 23 个 128 KB range ⇒ 光握手就 30 s；复用连接后只剩传输时间。
        u = urllib.parse.urlsplit(url)
        self._host = u.hostname
        self._port = u.port
        self._path = u.path + (('?' + u.query) if u.query else '')
        self._https = (u.scheme == 'https')
        self._conn = None

        # 但服务端吃得下 4 条并发连接（实测 8 块散射 8.2 s → 1.6 s，0 个 429）。
        # 所以顺序读到一个块时，顺手预取后 3 块；h5py 的 chunk 读大多是连续段。
        self._pool = None
        self._lock = threading.Lock()
        self._pending = set()
        # 默认 0：实测连续预取会把 NADC 的 429 桶打空（1 路预取 3 → 47 s/颗，
        # 比不预取还慢）。keep-alive 已经拿到大部分收益；预取只在明确知道
        # 服务端配额时用 DREAMS_PREFETCH=3 打开。
        self.prefetch = int(os.environ.get('DREAMS_PREFETCH', '0'))

    def _conn_open(self):
        if self._https:
            self._conn = http.client.HTTPSConnection(
                self._host, self._port, timeout=self.timeout,
                context=ssl.create_default_context())
        else:
            self._conn = http.client.HTTPConnection(
                self._host, self._port, timeout=self.timeout)
        return self._conn

    def _conn_close(self):
        try:
            if self._conn is not None:
                self._conn.close()
        except Exception:                                     # noqa: BLE001
            pass
        self._conn = None

    # ---- HTTP ----
    _last_req = 0.0

    def _fetch(self, off, n, throttle=True):
        end = min(off + n, self.size) - 1
        if end < off:
            return b''
        # 强制请求间隔：NADC 对突发请求直接 429，慢一点反而总时间更短
        if throttle:
            dt = time.time() - HttpRange._last_req
            if dt < _MIN_INTERVAL:
                time.sleep(_MIN_INTERVAL - dt)
            HttpRange._last_req = time.time()
        hdr = {'Range': f'bytes={off}-{end}',
               'User-Agent': 'dreams-remoteh5/1.0'}
        for attempt in range(4):
            try:
                c = self._conn or self._conn_open()
                c.request('GET', self._path, headers=hdr)
                r = c.getresponse()
                if r.status not in (200, 206):
                    code = r.status
                    r.read()
                    self._conn_close()
                    if code == 429:
                        if FAIL_FAST_429:
                            raise RateLimited(
                                f'NADC 429 限流（fail-fast，不重试）——{self.url}')
                        if attempt == 3:
                            raise RateLimited(
                                f'NADC 429 限流（第 {attempt+1} 次）—— 调大 '
                                f'DREAMS_HTTP_INTERVAL 再跑')
                        print(f'  [429] 等 {_RETRY_429_SLEEP}s 后重试（{self.url}）', flush=True)
                        time.sleep(_RETRY_429_SLEEP)
                        continue
                    if code in (500, 502, 503, 504):
                        time.sleep(5 * (attempt + 1))
                        continue
                    raise RateLimited(f'HTTP {code}')
                data = r.read()
                self.n_bytes += len(data)
                self.n_req += 1
                if self.verbose:
                    print(f'  [range] {off}-{end} -> {len(data)} B '
                          f'(#{self.n_req}, 累计 {self.n_bytes/1e6:.1f} MB)')
                return data
            except RateLimited:
                raise
            except (http.client.HTTPException, OSError, TimeoutError):
                self._conn_close()
                if attempt == 2:
                    raise
                time.sleep(3 * (attempt + 1))
        return b''

    def _block(self, i):
        if i in self._cache:
            return self._cache[i]
        data = self._fetch(i * self.block, self.block)
        self._cache[i] = data
        if self.prefetch > 0:
            self._prefetch(i)
        return data

    def _prefetch(self, i):
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=max(1, self.prefetch))
        for j in range(i + 1, i + 1 + self.prefetch):
            if j * self.block >= self.size:
                break
            if j in self._cache:
                continue
            with self._lock:
                if j in self._pending:
                    continue
                self._pending.add(j)
            self._pool.submit(self._fill, j)

    def _fill(self, j):
        """预取用独立连接（主连接不是线程安全的）。"""
        off = j * self.block
        end = min(off + self.block, self.size) - 1
        try:
            if self._https:
                c = http.client.HTTPSConnection(
                    self._host, self._port, timeout=self.timeout,
                    context=ssl.create_default_context())
            else:
                c = http.client.HTTPConnection(
                    self._host, self._port, timeout=self.timeout)
            try:
                c.request('GET', self._path, headers={
                    'Range': f'bytes={off}-{end}',
                    'User-Agent': 'dreams-remoteh5/1.0'})
                r = c.getresponse()
                if r.status in (200, 206):
                    self._cache[j] = r.read()
                else:
                    r.read()
            finally:
                c.close()
        except Exception:                                 # noqa: BLE001
            pass
        finally:
            with self._lock:
                self._pending.discard(j)

    # ---- io 接口 ----
    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        if whence == 0:
            self.pos = int(off)
        elif whence == 1:
            self.pos += int(off)
        elif whence == 2:
            self.pos = self.size + int(off)
        else:
            raise ValueError('bad whence')
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b''
        out = bytearray()
        while len(out) < n:
            i, j = divmod(self.pos, self.block)
            b = self._block(i)
            if not b:
                break
            piece = b[j:j + (n - len(out))]
            if not piece:
                break
            out += piece
            self.pos += len(piece)
        return bytes(out)

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
        self._cache.clear()
        self._conn_close()
        super().close()


# 同一 stamp 里连续取多颗星时，4 s 的冷 TTFB 只付一次；C 宽平均 39 颗/stamp。
_FILE_CACHE = OrderedDict()
_FILE_CACHE_MAX = int(os.environ.get("DREAMS_FILE_CACHE", "6"))


def _evict(url, size, block):
    key = (url, int(size), int(block))
    item = _FILE_CACHE.pop(key, None)
    if item is not None:
        f, fo = item
        try:
            f.close()
        except Exception:                                 # noqa: BLE001
            pass
        try:
            fo.close()
        except Exception:                                 # noqa: BLE001
            pass


def _cached_block(url, size, block=CHUNK, verbose=False):
    key = (url, int(size), int(block))
    if key in _FILE_CACHE:
        _FILE_CACHE.move_to_end(key)
        return _FILE_CACHE[key]
    f, fo = open_block(url, size, block=block, verbose=verbose)
    _FILE_CACHE[key] = (f, fo)
    while len(_FILE_CACHE) > _FILE_CACHE_MAX:
        _, (f0, fo0) = _FILE_CACHE.popitem(last=False)
        try:
            f0.close()
        except Exception:                                 # noqa: BLE001
            pass
        try:
            fo0.close()
        except Exception:                                 # noqa: BLE001
            pass
    return f, fo


def close_cached():
    while _FILE_CACHE:
        _, (f0, fo0) = _FILE_CACHE.popitem(last=False)
        try:
            f0.close()
        except Exception:                                 # noqa: BLE001
            pass
        try:
            fo0.close()
        except Exception:                                 # noqa: BLE001
            pass


atexit.register(close_cached)


def open_block(url, size, block=CHUNK, verbose=False):
    """返回 (h5py.File, HttpRange)。用完 close 两者。

    block 默认 128 KB —— 别用 MB 级：h5py 远程读是随机小读，
    块过大等于把每处几 KB 的访问放大成整块下载（实测差 380 倍）。
    """
    import h5py
    fo = HttpRange(url, size, block=block, verbose=verbose)
    f = h5py.File(fo, mode='r', driver='fileobj')
    return f, fo


def _lc_names(f):
    """lightcurve 组下所有 star_<id> 的名字 → {star_id: 数据集名}。

    ⚠️ 不要用它来决定取哪颗星：枚举 18,252 个成员的 group 会把整块 h5 的
    object header 全扫一遍（实测 235 次 range、492 MB，等于白下）。
    直接 `f['lightcurve/star_<id>']` 是按名查找，只走 B-tree 路径。
    """
    g = f['lightcurve']
    out = {}
    for k in g.keys():
        if k.startswith('star_'):
            try:
                out[int(k[5:])] = k
            except ValueError:
                pass
    return out


def star_curve(f, star_id, t_ref=None):
    """取一颗星的光变：返回 dict(mjd, flux, ferr, bg, npix, image_id)。

    字段名走 h5fields；bg / npix_phot 缺失时给 nan / 999，不让出图因此中断
    （出图只用到 mjd / flux / ferr）。
    """
    from dreams import h5fields as F
    key = f'lightcurve/star_{int(star_id)}'
    if key not in f:
        raise KeyError(f'{key} 不在这个块里')
    d = f[key][:]

    def _need(sem):
        got = F.find_field(d, sem, table='lightcurve')
        if got is None:
            raise F.UnresolvedField(
                f'lightcurve.{sem} 缺失。该组实际字段：{list(d.dtype.names)}。'
                f'若 DREAMS 改了列名，加进 dreams/h5fields.py 的 ALIASES。')
        return got

    k_iid, k_flux, k_ferr = _need('image_id'), _need('flux'), _need('ferr')
    k_bg = F.find_field(d, 'bg', table='lightcurve')
    k_npix = F.find_field(d, 'npix_phot', table='lightcurve')
    return dict(image_id=d[k_iid], flux=d[k_flux].astype('f8'),
                ferr=d[k_ferr].astype('f8'),
                bg=(d[k_bg] if k_bg else np.full(len(d), np.nan)),
                npix=(d[k_npix] if k_npix else np.full(len(d), 999)))


def remote_block(url, size, star_id, block=128 * 1024, verbose=False, stamp=None, band='z'):
    """只下几 MB，造出一个「只含一颗星」的 Block，可直接喂 fig.single_figure。

    实测（D02.S16.0101，495 MB 的块）：star 1761 → 1.2 MB / 9 次 range 请求 / 4 s。
    整块下载是 495 MB / 13 min，差 400 倍。

      下次同星同 band 0 请求。这就是项目「取数必存」纪律的唯一实现点。
    """
    from astropy.io import fits
    from astropy.wcs import WCS

    from dreams import contracts as K
    from dreams import npzcache as C
    from dreams import starcache as SC

    if stamp is not None:
        p = SC.path(stamp, star_id, band)
        if p.exists():
            try:
                return SC.load(p)
            except Exception:
                try:
                    p.unlink()
                except OSError:
                    pass

    # 流式路径不经过 npzcache 模块级注册时（或本函数被单独调用时）也要压掉
    # datfix 噪声。幂等：已注册过就什么也不做。
    K.silence_fits_datfix()

    f, fo = _cached_block(url, size, block=block, verbose=verbose)
    try:
        from dreams import h5fields as F
        mz = float(f['metadata'].attrs[K.MAG_ZERO_KEY])
        H = fits.Header.fromstring(f['reference/header'][()])
        f_lim = K.flux_limit(H)
        W = WCS(H)

        # 字段名走 h5fields（与 npzcache._assemble 同一张别名表）
        env = F.resolve(f, label=str(stamp or ''), star_id=int(star_id))
        k_img_iid = F.require_block(env, 'image', 'image_id')
        k_img_mjd = F.require_block(env, 'image', 'mjd')
        k_img_flag = env['image'].get('flag')
        k_sig_sub = env['image'].get('sigma_subt')
        k_npix_sub = env['image'].get('npix_subt')
        k_b_sid = F.require_block(env, 'baseline', 'star_id')
        k_fb = F.require_block(env, 'baseline', 'flux_base')
        k_fe = F.require_block(env, 'baseline', 'ferr_base')
        k_bx, k_by = env['baseline'].get('x'), env['baseline'].get('y')


        #   image_name（变长字符串）也读下来，远程 h5 上每条变长字符串都可能
        #   触发一次 Range 请求；实测单颗 500+ s 的主因就在这里。
        #   `dataset[field]` 只取该列，绕开 image_name 的 heap。
        img_ds = f['image/data']
        iid = np.asarray(img_ds[k_img_iid]).astype(np.int64)
        mjd = np.asarray(img_ds[k_img_mjd]).astype(np.float64)
        n_frame = len(iid)
        flag_img = (np.asarray(img_ds[k_img_flag]).astype(np.int16) if k_img_flag
                    else np.zeros(n_frame, np.int16))
        sig_sub = (np.asarray(img_ds[k_sig_sub]).astype(np.float32) if k_sig_sub
                   else np.zeros(n_frame, np.float32))
        npix_sub = (np.asarray(img_ds[k_npix_sub]).astype(np.int32) if k_npix_sub
                    else np.ones(n_frame, np.int32))
        bad_sub = (sig_sub > 3.0) | (npix_sub <= 0)
        order = np.argsort(mjd)
        # 与 npzcache._assemble 同步：帧级数组先排序，避免 bad_sub 用未排序顺序
        # 却被 idx（排序后位置）索引。image 表实测本就有序，但别依赖这个。
        flag_img_s = flag_img[order]
        bad_sub_s = bad_sub[order]
        iid_sorted = iid[order]
        n_frame = len(iid)


        #   旧代码 `base = f['baseline/data'][:]` 会把 18k 行的整张表读下来
        #   （chunk=128 行 ⇒ 约 143 次 Range 请求），再 flatnonzero 找 star_id；
        #   实测单颗出图 600+ s、最后 403。表是按 star_id 升序的（抽样验证），
        #   二分只读 ~log2(18252)≈15 行，每行一个 chunk，请求数降一个量级。
        base = f['baseline/data']
        n_base = int(base.shape[0])
        target = int(star_id)

        #   本地二分。旧写法 base[mid] 读 15 行 = 15 次 Range；远程每行一次
        #   请求，15 次就是 10+ s。整列读反而快。
        b_sid = np.asarray(base['star_id']).astype(np.int64)
        k = int(np.searchsorted(b_sid, target))
        if k >= n_base or int(b_sid[k]) != target:
            raise KeyError(f'{star_id} 不在 baseline')
        row = base[k]
        fb_raw = float(row[k_fb])
        fe_raw = float(row[k_fe])
        fb_cl, fe_cl = K.clamp_base_flux(np.array([fb_raw]), np.array([fe_raw]), f_lim)
        fb, fe = float(fb_cl[0]), float(fe_cl[0])
        clipped = np.int8(fb_raw < f_lim)
        # x/y 缺了给 nan：坐标只是辅助，不值得为它中断出图（W.all_pix2world 会返回 nan）。
        bx = float(row[k_bx]) if k_bx else np.nan
        by = float(row[k_by]) if k_by else np.nan

        d = f['lightcurve/star_%d' % int(star_id)][:]
        k_lc_iid = F.require_block(env, 'lightcurve', 'image_id')
        k_lc_flux = F.require_block(env, 'lightcurve', 'flux')
        k_lc_ferr = F.require_block(env, 'lightcurve', 'ferr')
        k_sig_phot = env['lightcurve'].get('sigma_phot')
        k_npix_phot = env['lightcurve'].get('npix_phot')
    except Exception:
        # 读坏了就把这条缓存丢掉，别让下一次复用坏句柄
        _evict(url, size, block)
        raise

    idx = C._frame_index(iid_sorted, d[k_lc_iid].astype(np.int64))
    keep = idx >= 0
    if not keep.all():
        idx, d = idx[keep], d[keep]

    flux_diff = d[k_lc_flux].astype(np.float64)
    ferr = d[k_lc_ferr].astype(np.float64)
    sig_phot = (d[k_sig_phot].astype(np.float64)
                if k_sig_phot else np.zeros(len(d)))
    npix_phot = (d[k_npix_phot].astype(np.float64)
                 if k_npix_phot else np.full(len(d), 999.0))
    with np.errstate(invalid='ignore', divide='ignore'):
        flux = fb - flux_diff
        snr = flux / ferr
    bad_phot = ((sig_phot > 3.0) | ~(ferr > 0) | ~np.isfinite(flux_diff)
                | ~np.isfinite(ferr) | (npix_phot < 25) | (ferr > 2e4)
                | ~np.isfinite(flux))
    bs = bad_sub_s[idx]
    flag = np.zeros(len(d), dtype=np.int8)
    flag[bs] = 1
    flag[bad_phot] = 2
    flag[bs & bad_phot] = 3

    obs = np.zeros(len(d), dtype=C.OBS_DTYPE)
    obs['star_idx'] = 0
    obs['image_idx'] = idx
    obs['flux_diff'] = np.nan_to_num(flux_diff, nan=0.0).astype(np.float32)
    obs['ferr'] = np.nan_to_num(ferr, nan=0.0).astype(np.float32)
    obs['flag'] = flag
    obs['img_flag'] = flag_img_s[idx]

    meta = np.zeros(1, dtype=C.META_DTYPE)
    meta['star_id'] = int(star_id)
    meta['flux_base'] = fb
    meta['ferr_base'] = fe
    meta['clipped'] = clipped
    meta['x'] = bx
    meta['y'] = by
    meta['n_raw'] = len(d)
    ra, dec = W.all_pix2world([bx], [by], 0)
    meta['ra'] = float(ra[0])
    meta['dec'] = float(dec[0])

    b = C.Block.__new__(C.Block)
    b.stamp = stamp or f'{url.split("id=")[-1]}:{star_id}'
    b.band = 'z'
    b.meta = meta
    b.obs = obs
    b.mjd = mjd[order]
    b.mag_zero = mz
    b.f_limit = f_lim
    b.n_frame = n_frame
    b._bounds = np.array([0, len(obs)])
    b._tsec = None
    b._gid = None
    b.remote_bytes = fo.n_bytes
    b.remote_reqs = fo.n_req
    if stamp is not None:
        try:
            SC.save(b, stamp, star_id, band)
        except Exception as e:                                    # noqa: BLE001
            import sys
            print(f"  [starcache] 写盘失败（不影响本次结果）：{type(e).__name__}: {e}",
                  file=sys.stderr, flush=True)
    return b


def selfcheck(url, size, star_id, verbose=True):
    """自检：走真实出图路径（remote_block），报下载了多少字节。

    ⚠️ 别用裸的 `f['lightcurve/star_X']` 来估：那条路径会触发 HDF5 对
    link heap / B-tree 的大范围遍历，实测 32.8 MB / 250 次请求；
    而走 remote_block（先读 image/baseline 再取 lightcurve）只要 2.7 MB / 21 次。
    同一颗星、同一个文件，差 12 倍 —— 基准必须用真实路径。
    """
    t0 = time.time()
    b = remote_block(url, size, star_id, stamp='selfcheck')
    dt = time.time() - t0
    lc = b.lightcurve(0, mode='fig')
    n = len(lc['t']) if lc else 0
    if verbose:
        print(f'{star_id}：{n} 帧可用')
        print(f'下载 {b.remote_bytes/1e6:.2f} MB / {b.remote_reqs} 个 range 请求，'
              f'耗时 {dt:.0f}s（整块 {size/1e6:.0f} MB）')
    return b.remote_bytes, n
