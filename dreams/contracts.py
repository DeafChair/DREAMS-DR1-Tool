# -*- coding: utf-8 -*-
"""DREAMS 数据契约：全部数值口径的唯一来源。

每一条都对应《数据契约_DREAMS_20261029.md》里的小节编号（C1..C10），
一律从本文件取，不许在别处再写一份常量。

★ 铁律：本文件之外的任何魔法数字，都算违约。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config as CFG

# ══════════════════════════════════════════════════════════════════
# 路径（可用环境变量覆盖，见 dreams/config.py）
# ══════════════════════════════════════════════════════════════════
ROOT = CFG.ROOT
PROJ = CFG.ROOT
LC_DIR = CFG.LC_DIR
STREAM_DIR = CFG.CACHE_DIR / 'stream'
CACHE_DIR = CFG.CACHE_DIR
DB_PATH = CFG.CACHE_DIR / 'dreams_blocks.db'
FIG_DIR = CFG.FIG_DIR
TABDIR = CFG.TABDIR
GATE_AREA = CFG.GATE_AREA
MANIFEST = CFG.MANIFEST
CATALOG = CFG.CATALOG
PROFILE = CFG.CACHE_DIR / 'block_profile.parquet'
LOGDIR = CFG.CACHE_DIR / 'logs'


# ══════════════════════════════════════════════════════════════════
# 临时区落盘判据（唯一实现）
# ══════════════════════════════════════════════════════════════════
def stream_path(stamp, band='z'):
    """块在临时区的落盘路径。别在别处拼这个文件名。"""
    return STREAM_DIR / f'lc_{stamp}_{band}.h5'


def on_disk(stamp, band='z', size_hint=None):
    """块是否**完整**落在临时区：存在、>1 MB、给了 size_hint 时逐字节相符。

      · prefetch.fetch      —— 缓存判据（要不要下）
      · pipeline.py         —— 429 分流（已下完的先算，缺的结转下一批）
      · dreams_cli stream   —— 要不要自己补下载

    为什么必须收口：旧写法三处各写一遍，且都只认 `size > 1e6`。
    被截断的块（curl 中途断、429 页写进去）会被当成"已下完"直接进装配，
    装配出来的是半块数据 —— 静默失败。给了 size_hint 就一定逐字节比。
    """
    p = stream_path(stamp, band)
    try:
        sz = p.stat().st_size
    except OSError:
        return False
    if sz <= 1e6:
        return False
    if size_hint is None:
        return True
    return sz == int(size_hint)

# 实测吞吐（C5 / C8），UI 只许显示实测值，不许显示估值
MEASURED = {
    'disk_d_seq_mbps': 40.0,        # D 盘顺序读，实测 633 MB/15.9 s
    'disk_e_seq_mbps': 1782.0,      # E 盘顺序读，实测
    'block_ingest_s': 79.8,         # 单块 h5→矩阵装配，18,934 星实测
    'gpu_ls_s': 2.2,                # 单块 GPU 窄带 LS，实测
    'dl_single_mbps': 1.21,         # NADC 单连接，实测
    'dl_4way_mbps': 3.93,           # 4 路并发，实测零 429
    'dl_16way_mbps': 4.77,          # 16 路瞬时，但连续 429
}

# ══════════════════════════════════════════════════════════════════
# C8 · 下载：并发与退避
# ══════════════════════════════════════════════════════════════════
DL_WORKERS = 6                  # 4 路零 429 (3.93 MB/s)，8 路待实测，默认 6 保守
DL_MAX_WORKERS = 8              # 硬上限，不许超过
DL_BACKOFF_BASE = 60            # 429 退避基数 s
DL_BACKOFF_CAP = 900            # 退避封顶 s
DL_RETRIES = 7
DL_MIN_ERR_BYTES = 4096         # 小于此值视为错误页（HTML）
DL_PAUSE_S = 1.5                # 每文件完成后主动降速

# ══════════════════════════════════════════════════════════════════
# C1 · 星等：必须用该块自己的 mag_zero，且 flux_base 必须先按 f_limit 钳制
# ══════════════════════════════════════════════════════════════════
MAG_ZERO_KEY = 'mag_zero'       # metadata.attrs
# 实测极差 0.022598 mag（12 块 z），硬编码必错
# 口径来源：官方 _official/read_lc.py L142 / L170-173 / L195-196


def flux_limit(header):
    """3-sigma Poisson 通量极限（DN）。官方 read_lc.py:142。

    f_limit = 3 * sqrt(PBKGRND / GAIN / NSTACK)
    """
    return 3.0 * float(np.sqrt(float(header['PBKGRND'])
                              / float(header['GAIN'])
                              / float(header['NSTACK'])))


def clamp_base_flux(flux_base, ferr_base, f_lim):
    """baseline 通量的钳制 + 误差加宽。官方 read_lc.py:170-174。

    """
    fb = np.asarray(flux_base, dtype=np.float64).copy()
    fe = np.asarray(ferr_base, dtype=np.float64).copy()
    low = fb < f_lim
    if np.any(low):
        fe = np.where(low, np.sqrt(fe ** 2 + (f_lim - fb) ** 2), fe)
        fb = np.where(low, f_lim, fb)
    return fb, fe


def mag_from_diff(mag_zero, flux_base, diff_flux):
    """差分图 → 星等。全项目唯一公式。

    mag = mag_zero - 2.5*log10(flux_base - diff_flux)
    调用方必须传入**已用 clamp_base_flux 钳制过**的 flux_base。
    """
    flux = np.asarray(flux_base, dtype=np.float64) - np.asarray(diff_flux, dtype=np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        mag = float(mag_zero) - 2.5 * np.log10(flux)
    return mag, flux


def mag_of_base(mag_zero, flux_base):
    """基准星等 mag_base = mag_zero - 2.5log10(flux_base)（钳制后）。"""
    with np.errstate(invalid='ignore', divide='ignore'):
        return float(mag_zero) - 2.5 * np.log10(np.asarray(flux_base, float))


def emag_from_ferr(flux, ferr):
    """通量误差 → 星等误差。"""
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.abs(2.5 / np.log(10) * np.asarray(ferr, float) / np.asarray(flux, float))


# ══════════════════════════════════════════════════════════════════
# C3 · 缓存层不过滤；过滤只在 LS 之前
# ══════════════════════════════════════════════════════════════════
EMAG_MAX_LS = 0.5               # LS 前允许的最大星等误差
EMAG_MAX_FIG = 0.5              # 出图允许的最大星等误差
SNR_MIN_LS = 5.0                # 单点信噪比下限
MIN_PTS = 30                    # 少于这个点数不参与 LS
FLAG_MAX_LS = 0                 # LS 用严格口径（flag==0 且 img_flag==0）
FLAG_MAX_FIG = 1                # 出图用宽松口径（保留更多点才看得见）


def ls_mask(flag, img_flag, snr, mag, merr, emag):
    """★ 只用于 LS / 出统计，不用于缓存。严格口径。

    缓存（npz）必须存全量点，否则换参数重算时必须回读 40 MB/s 的 D 盘。
    """
    return ((flag <= FLAG_MAX_LS) & (img_flag <= FLAG_MAX_LS) & (snr >= SNR_MIN_LS)
            & np.isfinite(mag) & np.isfinite(merr) & (merr > 0)
            & np.isfinite(emag) & (emag < EMAG_MAX_LS))


def fig_mask(flag, mag, emag, flux):
    """出图口径：宽松，保留更多点（否则振幅被滤小）。

    ★ 必须含 flux>0：负通量 log10 无定义，混进来会把箱中位峰谷拉大。
      实测 D01.N27.0304|2867：加 flux>0 与 flag<=1 后 20 箱峰谷 0.143，
      不加则虚高到 0.352。
    """
    return ((flag <= FLAG_MAX_FIG) & np.isfinite(mag) & np.isfinite(emag)
            & (emag < EMAG_MAX_FIG) & np.isfinite(flux) & (flux > 0))


# ══════════════════════════════════════════════════════════════════
# C3b · 深度分档（暗端基准重定_20261103.md 的三档，落库唯一来源）
# ══════════════════════════════════════════════════════════════════
# 论文只声明**单帧探测深度** z_AB≈22，从头到尾没声明过"变星搜索可用深度"。
# 两条独立路径（注入-恢复 + 帧数统计）一致给出：
#   z<=21.0    core    主搜区：帧数够，A>=0.4 回收 100%
#   21.0-21.5  ext     扩展区：低置信，回收 80%
#   z>21.5     beyond  物理边界外：帧数中位塌到 12，A=0.4 只回收 31%
#


#   这一列 —— 那句话只是个说法，任何人查库都分不出这 17 条。文档口径 ≠ 数据口径。
#
# 宪法不变：不剔源。beyond 只打标记，照常入库、照常参与搜索，只是查询时能分开。
Z_CORE_MAX = 21.0
Z_BOUNDARY = 21.5
DEPTH_ZONES = ('core', 'ext', 'beyond')


def depth_zone(zmag):
    """星等 → 深度分档；无效星等返回 None。

    ★ 无效星等返回 None 而不是 'core'：把"未知"当"好"是最容易发生的一类造假，
      z 缺失的候选不该被默认归进主搜区。
    """
    if zmag is None:
        return None
    try:
        z = float(zmag)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(z):
        return None
    if z <= Z_CORE_MAX:
        return 'core'
    if z <= Z_BOUNDARY:
        return 'ext'
    return 'beyond'


def beyond_depth(zmag):
    """是否 z>21.5（物理边界外）。无效星等返回 None，理由同 depth_zone。"""
    zn = depth_zone(zmag)
    return None if zn is None else int(zn == 'beyond')


# ══════════════════════════════════════════════════════════════════
# C3c · stderr 卫生：把已知无害的 astropy 头部提示压掉
# ══════════════════════════════════════════════════════════════════
_FITS_NOISE_SILENCED = []


def silence_fits_datfix():
    """压掉 `WCS(H)` 触发的 FITSFixedWarning（'datfix' made the change ...）。

      pipeline7.err 172 KB 里 828 行全是这条 —— 每装配一块就由
      `WCS(H)` 重算一次 DATE-OBS/DATE-END，内容永远是
      这是 astropy 把 MJD-END 补成 ISO 字符串，对测光、对周期、对坐标全无影响。
      它把真错误彻底埋了：172 KB 里真正的异常一条都没有，等于 stderr 完全失效。

    只压这一类，且只在调用点生效后长期有效；**不设 'ignore' 全局兜底**，
    其它 warning（含 FutureWarning）照旧可见 —— 那是要修的，不是要藏的。

    返回 True 表示这次调用完成了注册，False 表示之前已注册过（幂等）。
    """
    import warnings

    if _FITS_NOISE_SILENCED:
        return False
    from astropy.wcs import FITSFixedWarning
    warnings.filterwarnings('ignore', category=FITSFixedWarning)
    _FITS_NOISE_SILENCED.append(True)
    return True


# ══════════════════════════════════════════════════════════════════
# C4 · 振幅：20 箱中位峰谷，不是 p95-p5
# ══════════════════════════════════════════════════════════════════
AMP_NBINS = 20
AMP_MIN_PER_BIN = 3
AMP_MIN_BINS = 4


def phase_of(t_sec, p_min):
    """相位 = 时间 / 周期，**单位统一用秒**。

      t 是秒、P 是天，ph = t/P 等于真实相位 × 86400，取模后完全是混叠。
      表现为相位图上是 4–8 个锯齿起伏而不是干净的食双星 V 形，
      而 amp_binned 仍在"正常工作"，输出随机值 0.2–0.3 mag。
      C4 的验证判据太松（只要求 a20>0）没抓住它。
    """
    t = np.asarray(t_sec, dtype=np.float64)
    P = float(p_min) * 60.0
    if P <= 0 or not np.isfinite(P):
        return np.full(len(t), np.nan)
    return ((t - t.min()) / P) % 1.0


def amp_binned(t_sec, mag, p_min, nbins=AMP_NBINS, min_per_bin=AMP_MIN_PER_BIN):
    """相位折叠后箱中位曲线的峰谷差。返回 (amp, n_valid_bins)。

    t_sec: 秒（含光行时改正）   p_min: 周期（**分钟**）

    ★ 不要用 p95-p5：实测高估 3.2–4.7 倍（20 箱），10 箱更糟（低估振幅）。
      历史：D01.N27.0304|2867 p95-p5=0.665，20 箱=0.143。
    """
    t = np.asarray(t_sec, float)
    mag = np.asarray(mag, float)
    if len(t) < max(nbins, AMP_MIN_BINS):
        return np.nan, 0
    ph = phase_of(t, p_min)
    if not np.isfinite(ph).any():
        return np.nan, 0
    bins = np.linspace(0, 1, nbins + 1)
    idx = np.digitize(ph, bins) - 1
    by = [float(np.median(mag[idx == b])) for b in range(nbins)
          if int((idx == b).sum()) >= min_per_bin]
    if len(by) < AMP_MIN_BINS:
        return np.nan, len(by)
    return float(max(by) - min(by)), len(by)


def fold_rms(t_sec, mag, p_min, nbins=AMP_NBINS, min_per_bin=AMP_MIN_PER_BIN):
    """相位折叠后的箱内 RMS（点相对所属箱中位的离散）。"""
    t = np.asarray(t_sec, float)
    mag = np.asarray(mag, float)
    if len(t) < nbins * min_per_bin:
        return np.nan
    ph = phase_of(t, p_min)
    bins = np.linspace(0, 1, nbins + 1)
    idx = np.digitize(ph, bins) - 1
    res = []
    for b in range(nbins):
        m = idx == b
        if m.sum() < min_per_bin:
            continue
        res.append(mag[m] - np.median(mag[m]))
    if not res:
        return np.nan
    r = np.concatenate(res)
    return float(np.sqrt(np.mean(r ** 2)))


def amp_naive(t_sec, mag):
    """仅用于对照/诊断，绝不许进候选表。"""
    a = np.asarray(mag, float)
    return float(np.percentile(a, 95) - np.percentile(a, 5))


# ══════════════════════════════════════════════════════════════════
# 周期搜索：分频段（实测：D 段单独搜比全频段多 43% 候选）
# ══════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class Band:
    key: str
    p_min: float        # 分钟
    p_max: float        # 分钟
    df_uhz: float       # 频率步长 μHz
    alias_risk: bool    # 是否落在日谐波高风险区

    @property
    def f_lo(self):
        return 1e6 / (self.p_max * 60.0)

    @property
    def f_hi(self):
        return 1e6 / (self.p_min * 60.0)

    @property
    def nfreq(self):
        return int(max(1, round((self.f_hi - self.f_lo) / self.df_uhz)))

    def freqs(self):
        return np.arange(self.f_lo, self.f_hi, self.df_uhz, dtype=np.float64)


BANDS = (
    Band('S', 5.0, 120.0, 0.05, False),        # 目标真空区：密近双星 / BLAP / HADS
    Band('M', 120.0, 704.0, 0.025, False),     # 短周期变星（上界 660→704，见下）
    Band('L', 736.0, 1440.0, 0.02, True),      # 逼近 1 d（下界 780→736，见下）
    Band('X', 1500.0, 3000.0, 0.02, True),     # 1 d 以外，日混叠重灾区
)
BAND_BY_KEY = {b.key: b for b in BANDS}


#   原先 M 段上界 720 min、L 段下界 720 min，而 720 min = 12 h = **2 天谐波**，
#   对应 f = 23.148 μHz。结果：6 块数据里几百颗互不相关的星，P 全堆在
#   713–723 min（跨度仅 ±0.7%），把真信号淹没。
#   修法：M 段收到 660，L 段推到 780，X 段从 1500 起，三处都躲开 720/1440。
#


#     · 天区内 P ∈ (660,780) 的 OGLE 目标 **8,531 颗 = 11.4%**
#       其中 ECL-NC 4,443 / ECL-C 2,283 / RRab 1,498 / ELL 298 / RRc 8
#     · 洞里落在 L 段边界上的候选已经在堆积：779.7609 / 775.7684 这类**同一数值**
#       被互不相关的星共享（与 720 min 那次同一种病，只是换了个边界）
#     · 720±10 min 那条系统峰带里 1,386 颗（占洞里 16%），所以**不能整段打开**
#   修法：M 上界 660→**704**、L 下界 780→**736**，只留 704–736（±2.2% 绕 720）这一窄缝；
#   704/736 距 720 都是 2.2%，超 `is_alias_period` 的 2% 容差，不会被误标；
#   网格代价：M +64 点、L +65 点（0.025/0.02 μHz 两步长），可忽略。
#   ⚠️ 改 BANDS 会改 cfg_hash（`cfg_hash()` 把 bands 编进去）：旧行**不覆盖**
#   （主键 (stamp,star_id,band_grp,cfg_hash) 多版本并存），但**已删块的洞无法追溯**——
#   要补只能重下。这条写进 `单星核验_标准流程_20261106.md` §7。

# 单频段全扫（对照用，默认关闭）
BAND_FULL = Band('F', 5.0, 3000.0, 0.1, True)

# 采样窗函数：日谐波频率（μHz）。实测 1 d 处 W=0.5986
DAY_UHZ = 1e6 / 86400.0
WIN_ALIAS_THRESHOLD = 0.25      # W(f) 超过这个值标 alias，只标注不剔除

# 采样窗的强伪影周期（分钟）：n 天与 n 半天
ALIAS_PERIODS_MIN = tuple(
    [1440.0 / n for n in range(1, 9)] + [720.0 / n for n in range(1, 9)]
)


def is_alias_period(p_min, rel_tol=0.02):
    """P 是否落在采样窗的强伪影族上（1/n 天 与 1/(2n) 天）。

    实测：720 min（12 h）附近曾聚集几百颗互不相关的星 —— 2 天谐波边界效应。
    """
    if not np.isfinite(p_min) or p_min <= 0:
        return False
    for pa in ALIAS_PERIODS_MIN:
        if abs(p_min - pa) / pa <= rel_tol:
            return True
    return False


def window_power(Tsec, f_uhz):
    """采样窗函数在 f 处的归一化功率 |mean(exp(-2πi f T))|²。"""
    arg = 2.0 * np.pi * (float(f_uhz) * 1e-6) * np.asarray(Tsec, float)
    return float(abs(np.mean(np.exp(-1j * arg))) ** 2)


def day_harmonics(n_max=8):
    """前 n 个日谐波频率（μHz）及其周期（分钟）。"""
    return [(DAY_UHZ * n, 1440.0 / n) for n in range(1, n_max + 1)]


# ── SNR 门 ─────────────────────────────────────────────────────────
# 已知变星最低 snr=8.1（189 颗实测），所以落盘门不能高于 8，否则漏已知。
SNR_STORE = 8.0                 # 落盘门：进库，不剔源

#   但 snr=4.3 被 8 的门砍掉。S 段本来每块只出 1–6 条候选，放开量级可控，
#   符合"不剔源只排队"。所以只把 S 段降到 4，M/L/X 维持 8（那边候选成千条，降门会灌库）。
SNR_STORE_BY_BAND = {'S': 4.0, 'M': 8.0, 'L': 8.0, 'X': 8.0}

#   铁证：9.5–11.0 min 区间有 208 条候选，却来自 204 个不同的 star_id
#   —— 不同恒星各自给出同一周期，只可能是采样造成的，不是天体。
#   9.6 min = 8 × 72 s（帧间隔的整数倍），这一族是帧级采样边带。
#   只标注不删除（宪法），但 BLAP watchlist 与出图必须排除。

#   原因：9.4–10.7 min 这条带里藏着 7 颗真 BLAP（OGLE-BLAP-134/167/178/182/077/128/159，
#   占全表 BLAP 的 3.8%），一刀切等于预先放弃。
#   保留这段常量定义与 mark_artifact 函数（写进 cand.artifact 供参考），但不再参与筛选。
ARTIFACT_BANDS_MIN = ()


#   这一份给 verify_target 打 ARTIFACT 标记、给 verify_batch 排队用，从不参与取舍。
#   以前 verify_target 里自己写了一份常量，两处各写一份迟早分叉 —— 从这里取，别再复制。
ARTIFACT_BANDS_VERIFY = ((9.70, 10.20), (117.0, 122.0), (2800.0, 2900.0),
                         (1965.0, 1980.0), (1495.0, 1512.0))
SNR_FIG_TOPN_PCT = 2.0          # 出图门：每块取 top 2%
SNR_FIG_FLOOR = 15.0            # 出图门的绝对底线（二者取宽）


def snr_gate_for(band_key, params=None):
    """取某段的落盘门。唯一入口。

        全块只有 16 条候选；snr[4,5) 8 条 → 命中 OGLE 已知 5 条 (62.5%)，
        是随机基线（0.87%）的 72 倍，其中含 P=9.68 / 10.02 / 10.05 min。
        这 8 条全被门 8 砍掉。
      白噪声理论（Nf=63,889）：snr>4 全块期望 7.1e-11 颗，snr>3 期望 4.6e-6 颗
        ⇒ S 段门放到 4 甚至 3 都不会放进噪声。
      ⚠️ 这个函数必须被 period.search_block 调用，否则 SNR_STORE_BY_BAND
    """
    p = params or {}
    by = p.get('snr_store_by_band', SNR_STORE_BY_BAND)
    try:
        return float(by.get(band_key, p.get('snr_store', SNR_STORE)))
    except AttributeError:
        return float(p.get('snr_store', SNR_STORE))


def snr_normalized(power, nfreq, npts):
    """归一化 LS 功率 → SNR。白噪声在 Nf 个频率上的最大功率期望 ≈ ln(Nf)/n。

    ⚠️ 不同段 nfreq 不同 ⇒ pexp 不同 ⇒ **跨段 snr 不可横向比较**。
       跨段请用 power 或段内 rank。
    """
    pexp = np.log(max(int(nfreq), 2)) / np.maximum(np.asarray(npts, float), 1.0)
    return np.asarray(power, float) / np.maximum(pexp, 1e-30), pexp


# ══════════════════════════════════════════════════════════════════
# C6 · 系统峰判据：按频率格点，不按百分比
# ══════════════════════════════════════════════════════════════════
SYSP_N_GRID = 3                 # 落在 ±N 个格点内视为同一峰

#   · 周期相对差 1e-5 ≈ 一个 refine 格点（对 P_day 就是六位小数相同）；
#     旧值 0.02 是"周期相近"，在 M/L/X 段会把整个长周期堆积链成一族。
#   · 30 个物理目标（同混源簇只算一个），旧值 3 让全库 97.4% 的候选被标上。
SYSP_REL_TOL = 1e-5
SYSP_MIN_N = 30

#       （snr 最高的 14 颗 P 全落 2709–2921 min，跨度 ±4%，0.1% 窗口根本够不着）

# ══════════════════════════════════════════════════════════════════
# C7 · 过门表清单（唯一来源）
# ══════════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════
# 实测①：同一颗星跨 D01/D02 两个 stamp 的坐标差（官方 internal_id 配对，22,817 对）
#        p50=0.101″  p90=0.211″  p99=0.257″  max=0.263″（正好 1 pix）  RMS=0.131″
#        ⇒ 坐标本身没问题，角距阈值不是为了给坐标误差留余量。
# 实测②：PSF FWHM 中位 4.37 pix = 1.150″（p95 = 1.77″），取自 h5 image/data 的 fwhm 列。
# 实测③：银心块 D02.S13.0602（19,653 颗）邻居密度
#        1.0″ 内 95.3% 的星有邻居(p50=3)；1.5″ 内 99.8%(p50=7)；2.0″ 内 p50=12
#        ⇒ 「1.2″ 内有邻居」在银心等于全体命中，纯角距判据完全不可用。

#   D02.S13.0602 块内实测 r：
#     真混源对  2997↔9893 = +0.73   17574↔3132 = +0.66
#     非混源对  9769↔2997 = +0.22   9769↔17574 = +0.36   9769↔17595 = +0.40
#   ⇒ 阈值取 0.60：真混源 0.66–0.73 能抓到，非同源的 0.4 上界不会误伤。
# ★ 绝不能拿「折叠后 20 箱曲线」的相关当混源判据 —— 9769 与 2997 折叠曲线
#   r=0.96，逐帧只有 0.22。折叠形状相似 ≠ 同一份差分残差。
# ★ 块级共模（2000–3000 颗星逐帧中位）RMS 仅 0.0036 mag，去不去对 r 无影响，
#   所以不需要去共模。
BLEND_FWHM_ARCSEC = 1.150      # 实测中位 PSF FWHM
BLEND_RAD_FWHM = 2.0           # 几何宽筛半径 = 2×FWHM = 2.30″
BLEND_CORR_MIN = 0.60          # 逐帧残差 Pearson r 下限（实测真混源 0.66–0.73）
BLEND_MIN_FRAMES = 30          # 算相关所需共同帧数下限
BLEND_DFLUX_RATIO = (0.3, 3.0)  # Δmag×f_base 比值允许区间（同 Δf 指纹，仅作辅助标记）

# ══════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════
# 分工钉死，别处不许自己乘除 1440：
#   内部计算（BANDS 边界、phase_of、amp_binned、fold_rms）→ 一律分钟
#   对外存储 / 打印 / 出图 / 与 OGLE·VSX 对比            → 一律天

# 所以换算只能走下面这两个函数。
MIN_PER_DAY = 1440.0
DAYS_PER_MIN = 1.0 / 1440.0


def pmin_to_day(p_min):
    """分钟 → 天（标量或数组均可）。"""
    import numpy as np
    if p_min is None:
        return None
    return np.asarray(p_min, dtype=float) * DAYS_PER_MIN if isinstance(
        p_min, (list, tuple, np.ndarray)) else float(p_min) * DAYS_PER_MIN


def pday_to_min(p_day):
    """天 → 分钟（标量或数组均可）。"""
    import numpy as np
    if p_day is None:
        return None
    return np.asarray(p_day, dtype=float) * MIN_PER_DAY if isinstance(
        p_day, (list, tuple, np.ndarray)) else float(p_day) * MIN_PER_DAY


def fmt_period(p_min, nd=5):
    """统一打印格式：主显示 d，括号里留 min 便于跟旧记录核对。"""
    if p_min is None:
        return '-'
    return f'{p_min * DAYS_PER_MIN:.{nd}f} d ({p_min:.2f} min)'


MATCH_RAD_ARCSEC = 1.5
AREA_RA, AREA_DEC = 268.2, -30.0

#   但它返回的是 **HTTP 200 + `Postgres connect error` 文本**（774 B），不是 5xx —— 
#   `gate.fetch_mirror` 只查响应头里有没有 `<!DOCTYPE`/`<html>`，而 China-VO 错误页
#   开头是 `{\html {\head`（花括号），判据漏过 ⇒ 774 B 报错被当成功写盘并永久缓存。
#   哈佛实测 1.3 s / 真数据。判据已同步改成正向校验（必须含 `VizieR Astronomical Server`）。
ASU_MIRROR = 'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv'
# ★ -c.rs 的单位是 **角分**（不是度）。7200 角分 = 120°，覆盖整个南天；
#   实测能拉回 VSX 57 MB / CRTS 2.7 KB。曾经把它当度用（写 0.01 想查 1 角秒，

AREA_RS = 7200


@dataclass(frozen=True)
class GateTable:
    tag: str
    source: str          # 'mirror' | 'local'
    table: str = ''      # VizieR 表名（mirror 用）
    local: str = ''      # 本地 parquet（local 用）
    min_rows: int = 1    # ★ 期望最小行数；低于此值 = GATE_TABLE_ERR，不当"无命中"
    ra_col: str = ''
    dec_col: str = ''
    name_col: str = ''
    period_col: str = ''


GATE_TABLES = (
    # ASAS-SN ★ 走本地 parquet：实测 II/366 走镜像返回 HTTP 200 + 0 字节
    #   （同一时刻 VSX 拿到 57,490,542 B），静默少一张表会让命中率永久偏低。
    GateTable('ASAS-SN', 'local', local='asassn.parquet',
              min_rows=1000, ra_col='RAdeg', dec_col='DEdeg',
              name_col='ASASSN-V', period_col='Per'),

    #   （ℓ∈[−1.2,2.1], b∈[−2.8,−0.6]），OGLE-IV bulge 是覆盖最强的目录。
    #   实测代价：star 9090 的 P=80.420545 min 与 OGLE-BLG-DSCT-03637 的
    #   80.4199392 min 相对差 7e-6，漏掉它会把已登记的 DSCT 当新发现。
    #   （AGENTS.md §2.3 也写过「OGLE 接入优先级最高」）

    #   全表 226,721 → 595,841 行。此前所有食双星候选的「未命中」都不可信。
    GateTable('OGLE', 'local', local='ogle_ocvs2.parquet',
              min_rows=500_000, ra_col='ra', dec_col='dec',
              name_col='name', period_col='period_d'),

    #   VVV-RRab 人工核过；VIVACE 是 ML 分类，但每行都是真实 VVV 光变的变星，
    #   Prob 是"分类"置信度、不是"是否变星"——按"有就算"处理。
    GateTable('VVV-RRab', 'local', local='vvv_rrab_zoccali.parquet',
              min_rows=10_000, ra_col='RAJ2000', dec_col='DEJ2000',
              name_col='ID', period_col='Per'),
    GateTable('VIVACE', 'local', local='vivace.parquet',
              min_rows=300_000, ra_col='RA_ICRS', dec_col='DE_ICRS',
              name_col='VIVACE', period_col='Period'),
    GateTable('VSX', 'mirror', table='B/vsx/vsx', min_rows=100_000),
    GateTable('Gaia文献', 'mirror', table='J/A+A/674/A22/catalog', min_rows=10_000),
    GateTable('Milliquas', 'mirror', table='VII/294/catalog', min_rows=100),
    GateTable('ATLAS', 'mirror', table='J/AJ/156/241/table4', min_rows=100),
    GateTable('WISE', 'mirror', table='J/MNRAS/503/3975/catalog', min_rows=100),
    GateTable('CRTS', 'mirror', table='J/ApJS/213/9/table3', min_rows=100),
    GateTable('Arevalo分类', 'mirror', table='J/A+A/705/A247/catalog', min_rows=10),
    GateTable('TESS周期变星', 'mirror', table='J/ApJS/276/57/table5', min_rows=10),
    GateTable('g模脉动', 'mirror', table='J/A+A/703/A240/table3', min_rows=10),
    GateTable('单正弦变星', 'mirror', table='J/ApJS/268/4/table1', min_rows=10),
    GateTable('QSO-Fu2025', 'mirror', table='J/ApJS/279/54/table4', min_rows=10),
    GateTable('Quaia', 'mirror', table='J/A+A/706/A362/vaddcat', min_rows=10),
    GateTable('NEWS-QSO', 'mirror', table='J/A+A/644/A69/news', min_rows=10),
)
GATE_TAGS = tuple(t.tag for t in GATE_TABLES)

# ══════════════════════════════════════════════════════════════════
# C9 · mag_zero 逐块独立（实测：同 reference_id 下也有 5 个不同值）
# ══════════════════════════════════════════════════════════════════
REF_KEY = 'astrometric_reference_id'
# ★ 实测：reference_id=428 下 mag_zero ∈ {28.933885, 28.942468, 28.947025,
#   28.950434, 28.956483} 五个值；ref=424 下同样五个。
#   ⇒ mag_zero 既不能硬编码，也不能按 reference_id 复用。
#   ⇒ 唯一正确做法：每块开文件时从 metadata.attrs 读，且必须与块同生命周期。
MAG_ZERO_IS_PER_BLOCK = True


# ══════════════════════════════════════════════════════════════════
# 配置哈希：让"换参数重算"有据可查（多版本并存的基础）
# ══════════════════════════════════════════════════════════════════
def _grid_sig():
    return [[b.key, b.p_min, b.p_max, b.df_uhz] for b in BANDS]


def default_params():
    return {
        'bands': _grid_sig(),
        'use_full_band': False,
        'emag_max_ls': EMAG_MAX_LS,
        'snr_min_ls': SNR_MIN_LS,
        'min_pts': MIN_PTS,
        'snr_store': SNR_STORE,
        'snr_store_by_band': dict(SNR_STORE_BY_BAND),
        'amp_nbins': AMP_NBINS,
        'amp_min_per_bin': AMP_MIN_PER_BIN,
        'sysp_n_grid': SYSP_N_GRID,
        'match_rad_arcsec': MATCH_RAD_ARCSEC,
        'gate_tables': [[t.tag, t.source] for t in GATE_TABLES],
        'refine_df': 0.005,
        'refine_half': 0.15,
        'light_travel': True,
    }


def cfg_hash(params=None):
    p = params if params is not None else default_params()
    blob = json.dumps(p, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(blob.encode('utf-8')).hexdigest()[:12]


def npz_path(stamp, band='z'):
    """L1 缓存路径。与 cfg 无关 —— 缓存的是原始点，不是结果。"""
    return CACHE_DIR / f'{stamp}_{band}.npz'
