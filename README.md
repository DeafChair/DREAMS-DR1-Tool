# DREAMS-DR1-Tool

**简体中文** · [English](README.en.md)

面向 **DREAMS DR1** 公开数据的处理工具库与命令行脚本：读取 HDF5 光变，做周期搜索、
相位一致性检查、预白化、O−C、去势、已知星表检查、出图以及单目标核验。

## 关于 DREAMS

DREAMS（DECam Rogue Earths and Mars Survey）是一个 NOIRLab 时域巡天项目。它使用智利托洛洛山美洲际天文台（CTIO）布兰科 4 米望远镜上的 DECam 相机，自 2025 年 6 月起对银河系核球约 5 deg² 的区域（约 −1.2° ≲ ℓ ≲ +2.1°，−2.8° ≲ b ≲ −0.6°）进行分钟级重复成像，计划持续 3 年。

主要科学目标是通过微引力透镜搜寻地球至火星质量级别的流浪行星；分钟级采样也让数据适合研究恒星耀发、脉动变星等快速时变现象。z 波段单次曝光深度约 z_AB ≈ 22 mag，比以往同区域的时域巡天深约 2 mag。

### DREAMS DR1

DR1 是 2026 年发布的第一个公开数据版本，包含 59,372,789 颗恒星的 1,856 次 z 波段和 325 次 r 波段观测。数据按 stamp 和波段发布为 HDF5 光变文件，并附星表 `DREAMS_star_catalog_v1.h5`。

数据通过[西湖大学 DREAMS 门户](https://astro.westlake.edu.cn/dreams/)和 NADC 资源页公开获取。

使用时请引用：

> Yang, H., Zang, W., Valdes, F., et al. 2026, ApJS, 286, 12. DOI: [10.3847/1538-4365/ae8fd4](https://doi.org/10.3847/1538-4365/ae8fd4)

## 安装

需要 Python 3.10+。

```bash
pip install -e .
# 需要运行周期搜索（Torch，CPU 或 CUDA 均可）
pip install -e ".[period]"
# 需要在线 VizieR 查询（在线已知性检查 / vizier_list）
pip install -e ".[online]"
pip install -e ".[test]"
```

核心依赖：numpy、scipy、pandas、h5py、astropy、matplotlib、requests、pyarrow、astropy-healpix。

## 目录配置

所有路径都可以用环境变量覆盖（见 `dreams/config.py`）：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `DREAMS_ROOT` | 当前目录 | 根目录 |
| `DREAMS_H5_DIR` | `<root>/data/lightcurve` | 本地 h5 块目录 |
| `DREAMS_CACHE_DIR` | `<root>/cache` | npz 缓存目录 |
| `DREAMS_STAR_CACHE_DIR` | `<cache>/stars` | 单星 npz 缓存 |
| `DREAMS_FIG_DIR` | `<root>/figs` | 出图目录 |
| `DREAMS_TABLE_DIR` | `<root>/tables` | 本地星表目录 |
| `DREAMS_GATE_AREA` | `<tables>/gate_area` | 星表镜像缓存 |
| `DREAMS_MANIFEST` | `<root>/manifest.json` | 数据清单（含每个 h5 的 URL 和大小） |
| `DREAMS_CATALOG` | `<root>/data/catalog/DREAMS_star_catalog_v1.h5` | 星表文件 |
| `DREAMS_PACK_DIR` | `<cache>/packs` | 核验用单星 pack 缓存 |
| `DREAMS_DB` | `<root>/candidates.db` | 可选：候选库（SQLite） |
| `DREAMS_GAIA_FLAGS` | 无 | 可选：本地 Gaia DR4 交叉表 parquet |

## 主要功能

| 能力 | 模块 / 脚本 |
|---|---|
| h5 字段解析与数据口径 | `dreams/h5fields.py`、`dreams/contracts.py` |
| 整块 h5 → npz 缓存、批量矩阵 | `dreams/npzcache.py` |
| HTTP Range 单星/参考帧读取、单星缓存 | `dreams/remoteh5.py`、`dreams/starcache.py`、`dreams/fig.py` |
| 按坐标在块内定位星 | `dreams/locate.py` |
| 周期搜索、相位一致性、预白化、O−C、去势、别名 | `dreams/period.py`、`epoch.py`、`prewhiten.py`、`oc.py`、`detrend.py`、`alias.py` |
| 混源分析与去混 | `dreams/blend.py`、`dreams/deblend.py` |
| 已知星表交叉 | `dreams/knowncat.py`、`dreams/vizcone.py`、`dreams/vizier_live.py`、`dreams/gate.py` |
| 单星 / 相位 / 六联图 / finding chart | `dreams/fig.py`、`fig6.py`、`flatfig.py`、`ps1chart.py` |
| 单目标周期、已知性、出图、核验 | `scripts/period.py`、`known.py`、`figs.py`、`decline.py`、`verify.py`、`finding_chart.py` |
| 西湖门户单星取数 | `scripts/westlake.py` |
| VizieR 目录清单 | `scripts/vizier_list.py` |

## 示例图

目标：**OGLE-BLAP-019**，已知蓝大振幅脉动变星，DREAMS DR1 中 z ≈ 17.53，r−z ≈ 0.37，
周期 48.00461 分钟（gid 45011997）。数据为公开的 DREAMS DR1 光变，图由本工具生成。

![OGLE-BLAP-019 三联图](docs/images/blap019_triplet.png)

![OGLE-BLAP-019 六联图](docs/images/blap019_sixpanel.png)

## 用法示例

### 整块读取

```python
from dreams import npzcache

# 直接由本地 h5 装配（不落盘）
blk = npzcache.Block.from_h5("data/lightcurve/lc_D02.S7.0204_z.h5")
# 或先写入 npz 缓存（默认 DREAMS_CACHE_DIR）
npzcache.ingest("D02.S7.0204", band="z")
blk = npzcache.Block("D02.S7.0204", band="z")
```

### 单目标拉取与出图

```bash
# 单星三联图：本地缓存 / 本地 h5 / 远程 HTTP Range 任一可用即可
python scripts/figs.py one D02.S7.0204 9148 --period 9.412745
python scripts/figs.py one D02.S7.0204 9148 --period 9.412745 --band r
```

`--period` 单位为分钟。`DREAMS_DB` 被设置且存在对应候选时，也可以省略 `--period`。

### 参考叠加帧 finding chart

```bash
python scripts/finding_chart.py D01.N27.0304 2867
python scripts/finding_chart.py D01.N27.0304 2867 --size 27 --label "target"
```

读取 h5 的 `reference/image` 与 `reference/mask`，只取需要的部分。使用 `--local` 可指定本地 h5。

### 周期与相位分析

```bash
python scripts/period.py scan D02.S7.0204 9148
python scripts/period.py scan D02.S7.0204 9148 --bands S,M --json
python scripts/period.py fold D02.S7.0204 9148 --period 9.412745
python scripts/period.py prewhiten D02.S7.0204 9148 --pmin 5 --pmax 720
python scripts/period.py oc D02.S7.0204 9148 --period 9.412745
```

### 已知性检查

```bash
python scripts/known.py check --ra 268.6009 --dec -29.2801
python scripts/known.py check --ra 268.6009 --dec -29.2801 --online
python scripts/known.py check D02.S7.0204 9148
python scripts/known.py cone "17 54 24.22 -29 16 48.3" --radius 10
```

### 单目标核验

```bash
python scripts/verify.py D01.S28.0601 4304
python scripts/verify.py D01.S28.0601 4304 --period 12.3456 --online
```

输出 `verify.json`、`report.md` 和标准六联图；默认写入 `DREAMS_FIG_DIR/verify/`。

### 西湖门户单星取数

```bash
python scripts/westlake.py fetch --gids 40911108,6985829 --out cache/westlake
python scripts/westlake.py stats --out cache/westlake
```

### 其他脚本

```bash
# 下降支形态诊断
python scripts/decline.py show D02.N1.0303 1428 --period 921.62

# 指定坐标 1″ 内的全部 VizieR 目录
python scripts/vizier_list.py --ra 268.6009 --dec -29.2801 --var-only
```

## 数据的下载与使用说明

- 优先通过官方门户按目标下载（[西湖大学 DREAMS 门户](https://astro.westlake.edu.cn/dreams/)、
  NADC 资源页），或使用 `scripts/westlake.py` 按 `global_id` 取单星光变。
- `dreams/remoteh5.py` 只读取需要的字节范围（单颗星通常几十 KB 到几 MB，参考帧按需读取），
  不会下载整块 h5。批量下载、调度、流式清理不在本工具范围内。
- 请遵守公共数据服务的限流要求：单星取数脚本默认并发 ≤ 8、带请求间隔与 429 退避。
- 数据口径：时间轴为 mjd（中位曝光时刻，做光行时改正后使用）；星等由该块自己的
  `mag_zero` 与 `flux_base` 计算，`flux_base` 先按 `f_limit` 钳制。

## 测试

```bash
pytest
```

## 许可

MIT，见 [LICENSE](LICENSE)。
