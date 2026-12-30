# DREAMS-DR1-Tool

[简体中文](README.md) · **English**

Tools and command-line scripts for working with the public **DREAMS DR1** dataset:
reading HDF5 light curves, period search, phase-coherence checks, prewhitening,
O−C analysis, detrending, known-catalog lookups, plots and single-target checks.

## About DREAMS

DREAMS (DECam Rogue Earths and Mars Survey) is a NOIRLab time-domain survey. It uses the DECam camera on the 4-meter Víctor M. Blanco Telescope at CTIO, Chile, and has been imaging a 5 deg² region toward the Galactic bulge (about −1.2° ≲ ℓ ≲ +2.1°, −2.8° ≲ b ≲ −0.6°) at minute cadence since June 2025, with a planned duration of three years.

Its primary science goal is to detect low-mass free-floating planets through microlensing. The minute-level cadence also supports studies of stellar flares, pulsating stars and other rapid variability. The single-exposure depth reaches z_AB ≈ 22 mag, about 2 mag deeper than previous time-domain surveys in the same region.

### DREAMS DR1

DR1 is the first public data release, published in 2026, containing 1,856 z-band and 325 r-band observations of 59,372,789 stars. Light curves are distributed as HDF5 files per stamp and band, together with the star catalog `DREAMS_star_catalog_v1.h5`.

The data are available through the [Westlake University DREAMS portal](https://astro.westlake.edu.cn/dreams/) and the NADC resource page.

Please cite:

> Yang, H., Zang, W., Valdes, F., et al. 2026, ApJS, 286, 12. DOI: [10.3847/1538-4365/ae8fd4](https://doi.org/10.3847/1538-4365/ae8fd4)

## Install

Python 3.10+.

```bash
pip install -e .
pip install -e ".[period]"   # torch for period search (CPU or CUDA)
pip install -e ".[online]"   # astroquery for live VizieR queries
pip install -e ".[test]"
```

Core dependencies: numpy, scipy, pandas, h5py, astropy, matplotlib, requests,
pyarrow, astropy-healpix.

## Configuration

All paths can be overridden with environment variables (see `dreams/config.py`):

| Variable | Default | Meaning |
|---|---|---|
| `DREAMS_ROOT` | current directory | project root |
| `DREAMS_H5_DIR` | `<root>/data/lightcurve` | local h5 blocks |
| `DREAMS_CACHE_DIR` | `<root>/cache` | npz cache |
| `DREAMS_STAR_CACHE_DIR` | `<cache>/stars` | per-star npz cache |
| `DREAMS_FIG_DIR` | `<root>/figs` | plots |
| `DREAMS_TABLE_DIR` | `<root>/tables` | local catalogues |
| `DREAMS_GATE_AREA` | `<tables>/gate_area` | cached catalogue tables |
| `DREAMS_MANIFEST` | `<root>/manifest.json` | file manifest (URL + size per h5) |
| `DREAMS_CATALOG` | `<root>/data/catalog/DREAMS_star_catalog_v1.h5` | star catalogue |
| `DREAMS_PACK_DIR` | `<cache>/packs` | single-target check packs |
| `DREAMS_DB` | `<root>/candidates.db` | optional candidate SQLite database |
| `DREAMS_GAIA_FLAGS` | unset | optional local Gaia DR4 crossmatch parquet |

## Example figures

Target: **OGLE-BLAP-019**, a known blue large-amplitude pulsator in DREAMS DR1
(z ≈ 17.53, r−z ≈ 0.37, period 48.00461 min, gid 45011997). Plots generated
from the public DREAMS DR1 light curve with this toolkit.

![OGLE-BLAP-019 triplet](docs/images/blap019_triplet.png)

![OGLE-BLAP-019 six-panel figure](docs/images/blap019_sixpanel.png)

## Usage

```bash
# block reading (Python)
python -c "from dreams import npzcache; b = npzcache.Block.from_h5('lc_D02.S7.0204_z.h5')"

# single-star triplet plot
python scripts/figs.py one D02.S7.0204 9148 --period 9.412745

# reference-image finding chart
python scripts/finding_chart.py D01.N27.0304 2867

# period search / fold / prewhiten / O-C
python scripts/period.py scan D02.S7.0204 9148
python scripts/period.py fold D02.S7.0204 9148 --period 9.412745
python scripts/period.py prewhiten D02.S7.0204 9148 --pmin 5 --pmax 720
python scripts/period.py oc D02.S7.0204 9148 --period 9.412745

# known-object checks
python scripts/known.py check --ra 268.6009 --dec -29.2801 --online

# single-target verification (JSON + report + six-panel figure)
python scripts/verify.py D01.S28.0601 4304

# single-star fetch from the Westlake portal
python scripts/westlake.py fetch --gids 40911108,6985829 --out cache/westlake

# decline-branch morphology and VizieR catalogue listing
python scripts/decline.py show D02.N1.0303 1428 --period 921.62
python scripts/vizier_list.py --ra 268.6009 --dec -29.2801 --var-only
```

## Data access notes

- Prefer the official portals for downloads, or `scripts/westlake.py` for
  single-star light curves by `global_id`.
- `dreams/remoteh5.py` uses HTTP Range requests for just the bytes needed for a
  single star or reference image; it does not download whole h5 blocks. Bulk
  downloading, scheduling and streaming pipelines are out of scope.
- Respect public service rate limits (the fetch helper defaults to workers ≤ 8,
  a small request interval and 429 backoff).
- Time is mjd; magnitudes use each block's own `mag_zero` and `flux_base`, with
  `flux_base` clamped at `f_limit`.

## Tests

```bash
pytest
```

## License

MIT. See [LICENSE](LICENSE).
