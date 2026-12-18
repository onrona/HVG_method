# HVG_method

**Hybrid Variance-Gradient (HVG) retrieval of Planetary Boundary Layer Height (PBLH) from ESA
EarthCARE ATLID observations.**

Reference implementation for:

> Rodriguez-Navarro, O., Muniz-Rosado, E., Haefele, A., Sauvageat, E., Diaz-Zurita, L.,
> Naval-Hernandez, G., Cazorla, A., Perez-Ramirez, D., Alados-Arboledas, L., and
> Navas-Guzman, F.: *Improving Planetary Boundary Layer Height Retrievals from EarthCARE
> ATLID Observations Using a Hybrid Variance-Gradient Approach* (manuscript in preparation).
> See [`CITATION.cff`](CITATION.cff).

HVG retrieves the PBLH at a user-chosen location from an ATLID attenuated-backscatter
overpass by combining a local-variance diagnostic with a vertical-gradient diagnostic over an
anisotropically-smoothed along-track window, pooling several nearby profiles into a consensus
vote, and propagating the instrument's own per-pixel uncertainty through a Monte Carlo
resampling of the whole retrieval. It is a clean-room, self-contained extraction of the method
described in the paper above, independent of the authors' internal research codebase, meant to
be installable, testable, and citable on its own.

## Method summary

Given one ATLID overpass (A-EBD attenuated backscatter, optionally A-FM cloud/feature mask) and
a reference latitude/longitude:

1. **Window extraction** — take the ATLID profile closest to the reference point, plus a fixed
   number of profiles before and after it along the track (31 profiles by default, ~30 km).
2. **Cloud screening** (optional, needs A-FM) — discard profiles whose own cloud/attenuated-signal
   fraction, or that of either neighbour, exceeds a threshold; reject the whole overpass if too
   much of the window is discarded.
3. **Anisotropic diffusion** — denoise the 2-D (height x along-track) backscatter matrix with
   Perona-Malik diffusion, with the edge-stopping parameter kappa set adaptively from the
   matrix's own vertical-gradient statistics.
4. **Variance/gradient diagnostics** — compute a normalized local-variance profile and a
   normalized, decreasing vertical log-gradient profile for every profile in the window.
5. **Per-profile candidate detection** — on a subset of profiles centered on the reference
   profile, pick the lowest variance maximum confirmed by the gradient diagnostic (or, failing
   that, the lowest unconfirmed maximum) within a configurable height search range.
6. **Consensus vote** — score each candidate by how many of the other candidates (from the same
   profile subset) fall within a small height tolerance of it; the representative profile's
   highest-scoring candidate is the retrieved PBLH.
7. **Monte Carlo uncertainty** — perturb the backscatter matrix with the instrument's reported
   per-pixel uncertainty, re-run steps 3-5 at the representative profile many times, and report
   the median and a percentile spread (16th/84th by default) of the resulting PBLH.

Every numeric choice above (window size, height search range, diffusion parameters, consensus
tolerance, Monte Carlo settings, ...) is a configuration value — see
[`config/default_config.yaml`](config/default_config.yaml), defaulted to the values reported in
the manuscript.

What this package deliberately does **not** do: compare against A-ALD/A-CLA, or use any
ground-based reference instrument. Output is a single results table (see [Output](#output)
below); optionally, a per-case summary figure can also be generated (see
[Summary figures](#summary-figures)) — it only ever shows this package's own retrieval, never a
second product or reference to compare against.

## Installation

Requires Python >= 3.9.

### Option A — setup script (recommended)

```bash
# Linux/macOS
./setup_environment.sh

# Windows
setup_environment.bat
```

Creates `venv/`, installs `requirements.txt`, and installs this package in editable mode
(`pip install -e .`).

### Option B — manual venv

```bash
python -m venv venv
source venv/bin/activate        # venv\Scripts\activate on Windows
pip install -r requirements.txt
pip install -e .
```

### Option C — conda

```bash
conda env create -f environment.yml
conda activate hvg_method
```

### Verify the install

```bash
pytest
python examples/run_example.py
```

## Quick start

### As a command-line tool

Single overpass:

```bash
hvg-retrieve --aebd /path/to/ECA_EXAE_ATL_EBD_2A_..._....h5 \
             --afm  /path/to/ECA_EXAE_ATL_FM__2A_..._....h5 \
             --reference-lat 52.30 --reference-lon 4.80 \
             --output results.csv
```

`--afm` is optional but recommended (without it, cloud screening is skipped). Several cases at
once, via a manifest CSV with columns `aebd_path`, `reference_lat`, `reference_lon` and optionally
`afm_path`, `case_id`:

```bash
hvg-retrieve --manifest cases.csv --output results.csv
```

Use `--config path/to/your_config.yaml` to override any parameter (see
[Configuration](#configuration)); omitted, the packaged defaults are used. Add `--figures-dir` (and
set `output.save_summary_figures: true` in your config) to also save a per-case summary figure —
see [Summary figures](#summary-figures).

### As a library

```python
from hvg_method import load_config, process_overpass, case_result_to_rows

config = load_config()  # or load_config("my_config.yaml")
result = process_overpass(
    aebd_path="ECA_EXAE_ATL_EBD_2A_..._....h5",
    afm_path="ECA_EXAE_ATL_FM__2A_..._....h5",
    reference_lat=52.30,
    reference_lon=4.80,
    config=config,
)
print(result.selected_pblh_m, result.monte_carlo.median_m)
rows = case_result_to_rows(result)  # list[dict], one row per candidate
```

`process_overpass` raises `CollocationError`, `CloudScreeningRejection` or `NoCandidateError`
when a case must be rejected (reference point too far from the track, too many clouded profiles,
no detectable candidate); `run_batch` catches these per-row instead of raising, so a batch never
aborts on one bad case.

### Example

No real ESA data ships with this repository. ATLID products are openly accessible to anyone with
a free ESA [EO Sign In](https://eoiam-idp.eo.esa.int/) account, via ESA's
[MAAP Explorer](https://explorer.maap.eo.esa.int/) (see
[ESA's EarthCARE data page](https://earth.esa.int/eogateway/missions/earthcare/data) for the
access steps) — but ESA's data policy does not allow redistributing the products themselves, so
none are bundled here. Instead,
[`examples/`](examples/) builds a synthetic A-EBD/A-FM file pair with the same HDF5 layout and
variable names as the real products, and runs the full pipeline against it:

```bash
python examples/run_example.py
```

This prints a summary (synthetic ground truth vs. retrieved PBLH, Monte Carlo spread, selected
profile location) and writes the full candidate table to `examples/output/example_result.csv`.
See [`examples/README.md`](examples/README.md) for details, including how to point `hvg-retrieve`
at real MAAP-downloaded files.

## Configuration

All tunable parameters live in one YAML file, grouped by pipeline stage:

| Section | Controls |
| `data` | along-track window width, max analysis height, collocation radius, backscatter QC bounds |
| `cloud_screening` | enable/disable, cloud-fraction threshold, max allowed discarded fraction |
| `diffusion` | Perona-Malik iteration count, step size, adaptive-kappa percentile, edge-stopping function |
| `diagnostics` | local-variance window width |
| `detection` | PBLH search height range (min/max) |
| `consensus` | number of profiles before/after the reference profile used for the vote, consensus height tolerance |
| `monte_carlo` | enable/disable, number of simulations, random seed, uncertainty percentiles |
| `output` | file format, whether to keep unselected candidates in the output, whether to save per-case summary figures |

Defaults in [`config/default_config.yaml`](config/default_config.yaml) match the manuscript;
override any subset by copying that file and passing `--config your_copy.yaml` (CLI) or
`HVGConfig.from_yaml("your_copy.yaml")` (library). Unknown keys raise an error rather than being
silently ignored.

## Output

A single long-format table (CSV by default, or Parquet via `output.format` /
`--output-format parquet`): one row per *candidate* layer per case, with case-level fields
repeated on every row and the chosen layer flagged by `is_selected_pblh`.

| Column | Meaning |
| `case_id`, `status` | case identifier; `"ok"` or `"rejected"` |
| `rejection_reason` | present only when `status == "rejected"` |
| `orbit_frame` | parsed orbit/frame id |
| `reference_latitude`, `reference_longitude` | the point the user asked to retrieve PBLH at (e.g. a ground station); the only location input the pipeline needs to pick which ATLID profile to use |
| `distance_to_reference_km` | distance from `reference_latitude`/`reference_longitude` to the *closest ATLID profile* in the overpass (the along-track window's center profile) — not generally 0, since the satellite ground track rarely passes exactly over the reference point; `CollocationError` is raised instead if this exceeds `data.collocation_radius_km` |
| `n_profiles_in_window`, `n_profiles_discarded_by_cloud` | window bookkeeping |
| `kappa_used` | adaptive diffusion kappa actually used for this case |
| `selected_pblh_m` | the retrieved PBLH (repeated on every candidate row for convenience) |
| `selected_profile_latitude/longitude/time/elevation_m` | location, time and surface elevation of the profile the retrieval was computed on |
| `mc_*` | Monte Carlo summary: `n_valid`/`n_requested`, `median_pblh_m`, `std_m`, `lower_percentile_m`, `upper_percentile_m` |
| `profile_offset` | this candidate's along-track offset (in profiles) from the reference profile |
| `profile_latitude`, `profile_longitude`, `profile_time` | location/time of *this* candidate's own profile |
| `candidate_height_m` | this candidate's detected height: the one of `profile_detected_heights_m` used in the cross-profile consensus vote (lowest confirmed layer, or lowest layer of any kind if none was confirmed) |
| `profile_detected_heights_m` | *every* layer height the variance-gradient diagnostic found in this candidate's own profile (ascending, `;`-separated, metres), not just `candidate_height_m` — e.g. `"320;1203;2874"` |
| `confirmed_by_gradient` | whether the gradient diagnostic confirmed this candidate |
| `consensus_score` | how many other candidates agreed with this one |
| `is_selected_pblh` | `True` for exactly one row per successful case |

Set `output.include_unselected_candidates: false` to keep only the selected row per case.

All latitude/longitude columns are rounded to 3 decimals (~110 m) and all PBLH-related height
columns (`selected_pblh_m`, `candidate_height_m`, `mc_median_pblh_m`, `mc_std_m`,
`mc_lower_percentile_m`, `mc_upper_percentile_m`) are rounded to the nearest integer metre; this
rounding is applied once, on write (`write_results`), not during the retrieval itself.

## Summary figures

Set `output.save_summary_figures: true` (or, in library code, `config.output.save_summary_figures
= True`) to additionally save one `summary_figure_case_<date>.png` per case:

- **Quicklook** — an ESA-quicklook-style curtain (log color scale, dual lat/lon and UTC/LST axes)
  around the reference point, with its location marked by a dashed line. Shown here is
  `output.quicklook_window_seconds` (+/-60 s by default) of along-track context pulled directly
  from the A-EBD file — wider than the (profile-count-bounded) analysis window itself, which is
  typically just a few seconds wide.
- **Candidate layers** — the diffusion-smoothed profile at the consensus-selected profile, with
  every layer `profile_detected_heights_m` found on it marked, and the one picked as PBLH drawn as
  a reference line.
- **Monte Carlo summary** — that same profile's Monte Carlo spread (boxplots at coarse height
  levels) and the resulting PBLH distribution (histogram + KDE, median and percentile band).

This never shows a second product or ground-truth reference to compare against (see
[Method summary](#method-summary)) — only this package's own retrieval.

Requires matplotlib, an optional dependency (`pip install hvg-method[visualization]`, or install
`matplotlib` directly — it's commented in `requirements.txt`/`environment.yml`), only imported
when the flag is actually on. On the CLI, figures are saved under `--figures-dir` (defaults to a
`figures/` subdirectory next to `--output`); as a library, pass `figures_dir=` to
`process_overpass`/`run_batch`.

## Repository layout

```.
config/default_config.yaml   default, manuscript-matched parameters
src/hvg_method/               the package
  io_earthcare.py              reads A-EBD/A-FM HDF5 products (bare or zipped)
  preprocessing.py             window extraction, cloud screening, gap filling
  diffusion.py                 Perona-Malik anisotropic diffusion
  diagnostics.py                normalized variance/gradient diagnostics
  detection.py                  per-profile candidate detection + consensus ranking
  montecarlo.py                 uncertainty propagation
  pipeline.py                   end-to-end orchestration, CSV/Parquet output
  visualization.py               optional per-case summary figure (matplotlib)
  cli.py                         hvg-retrieve entry point
  config.py                     typed configuration (dataclasses <-> YAML)
  geo.py                         haversine distance / closest-profile lookup
examples/                     synthetic-data generator + runnable example
tests/                        unit and end-to-end tests (pytest)
```

## Testing

```bash
pytest
```

Tests use a synthetic A-EBD/A-FM overpass (same generator as the example) and in-memory
fixtures; no external data access is required.

## Data access

This package reads ESA EarthCARE ATLID Level-2a A-EBD and A-FM products (HDF5, ESA baseline
naming convention). These products are openly accessible to anyone: create a free
[EO Sign In](https://eoiam-idp.eo.esa.int/) account (ESA's authentication system for its Earth
Observation services), then browse and download them from ESA's
[MAAP Explorer](https://explorer.maap.eo.esa.int/) — see
[ESA's EarthCARE data page](https://earth.esa.int/eogateway/missions/earthcare/data) for the full
access steps. They are **not** included in this repository because ESA's data policy does not
allow redistributing the products themselves.

## License

[MIT](LICENSE).

## Citing this software

[![DOI](https://img.shields.io/badge/DOI-10.6084%2Fm9.figshare.35396320.v2-blue)](https://doi.org/10.6084/m9.figshare.35396320.v2)

This software is archived on figshare:

> Rodríguez-Navarro, Onel; Navas-Guzmán, Francisco (2026). HVG_method: Hybrid Variance-Gradient
> PBLH retrieval from EarthCARE ATLID. figshare. Software.
> <https://doi.org/10.6084/m9.figshare.35396320.v2>

See [`CITATION.cff`](CITATION.cff) for machine-readable citation metadata, and cite the
manuscript above once published.
