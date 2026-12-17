# Example

Real EarthCARE ATLID products (A-EBD, A-FM) are openly accessible to anyone with a free ESA
[EO Sign In](https://eoiam-idp.eo.esa.int/) account, via ESA's
[MAAP Explorer](https://explorer.maap.eo.esa.int/) (see
[ESA's EarthCARE data page](https://earth.esa.int/eogateway/missions/earthcare/data) for the
access steps) — but ESA's data policy does not allow redistributing the products themselves, so
none are bundled with this repository. This directory instead
builds a **synthetic** overpass with the same file layout and variable names
as the real A-EBD/A-FM products, so the whole pipeline (window extraction,
cloud screening, anisotropic diffusion, variance/gradient diagnostics,
consensus vote, Monte Carlo uncertainty) can be exercised end to end without
any external data access.

## Run it

```bash
python examples/run_example.py
```

This generates `examples/data/*.h5` (a two-layer aerosol backscatter
profile, PBL top varying smoothly along the track around a known value) and
writes the full result table to `examples/output/example_result.csv`.

## Using real data instead

Once you have A-EBD/A-FM files from MAAP:

```bash
hvg-retrieve --aebd /path/to/ECA_EXAE_ATL_EBD_2A_..._....h5 \
             --afm  /path/to/ECA_EXAE_ATL_FM__2A_..._....h5 \
             --reference-lat 52.30 --reference-lon 4.80 \
             --output results.csv
```

or, for several cases at once, build a manifest CSV (columns `aebd_path`,
`reference_lat`, `reference_lon`, optionally `afm_path`, `case_id`) and run:

```bash
hvg-retrieve --manifest cases.csv --output results.csv
```

See the top-level `README.md` for the output columns and `config/
default_config.yaml` for every tunable parameter.

## Real-data example

[`real_case_example/summary_figure_camborne_20250407_orbit4872B.png`](real_case_example/summary_figure_camborne_20250407_orbit4872B.png)
is the `output.save_summary_figures` summary figure from one real EarthCARE overpass, kept here
only as a **pre-rendered PNG** (never the source A-EBD/A-FM files themselves, which cannot be
redistributed — see above) to show what the tool's output looks like on real data, not just the
synthetic example:

- **Station**: Camborne, UK (reference point 50.214°N, 5.321°W)
- **Date / orbit**: 2025-04-07, orbit 4872B
- **Retrieved PBLH**: 1080 m (Monte Carlo median; 16-84th percentile [257, 1080] m, reflecting
  this overpass's actual per-pixel measurement uncertainty — unlike the synthetic example, where
  the injected noise is small enough that the spread collapses almost to a point)

Reproduced with:

```python
from hvg_method import load_config, process_overpass

config = load_config()
config.output.save_summary_figures = True
result = process_overpass(
    aebd_path="ECA_EXBA_ATL_EBD_2A_20250407T013829Z_20250914T121136Z_04872B.ZIP",
    afm_path="ECA_EXBA_ATL_FM__2A_20250407T013829Z_20250914T110827Z_04872B.ZIP",
    reference_lat=50.214, reference_lon=-5.321,
    config=config, case_id="camborne_20250407_orbit4872B",
    figures_dir="figures",
)
```
