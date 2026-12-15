# Example

Real EarthCARE ATLID products (A-EBD, A-FM) are distributed through ESA's
[MAAP platform](https://portal.maap.eo.esa.int/) under ESA/JAXA's own data
policy and cannot be bundled with this repository. This directory instead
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
