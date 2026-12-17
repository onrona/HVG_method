# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this repository is

`HVG_method` is a standalone, publishable extraction of the Hybrid Variance-Gradient (HVG)
PBLH-retrieval algorithm described in Rodriguez-Navarro et al., "Improving Planetary Boundary
Layer Height Retrievals from EarthCARE ATLID Observations Using a Hybrid Variance-Gradient
Approach" (manuscript in preparation; see `CITATION.cff`). It was extracted from the authors'
internal research monorepo (`onrona_functions`, specifically `pblh_montecarlos/pblh_montecarlos_cpd.py`
and its dependencies on `ceilo/` and `pblh_dijkstra/matriz_datos.py`) and rewritten to be
self-contained, installable, tested, and citable on its own (GitHub -> Zenodo for the paper's
citation). It intentionally does **not** depend on that monorepo.

See `README.md` for the method summary, install/usage instructions, config reference, and output
schema — read it first. This file only covers things useful for *editing* the code that aren't in
the README.

## Setup and commands

```bash
./setup_environment.sh   # or setup_environment.bat on Windows — creates venv/, pip install -e .
pytest                    # full test suite, no external data needed
python examples/run_example.py   # end-to-end run on synthetic data
```

Python >= 3.9. `src/`-layout package (`src/hvg_method/`), installed editable.

## Design decisions worth knowing before changing parameters or behavior

- **Defaults follow the manuscript's literal description, not the original research code's
  hardcoded values**, wherever the two disagreed. This was a deliberate choice (confirmed with
  the user) when first building this repo. Known reconciled discrepancies, all in
  `config/default_config.yaml` / `src/hvg_method/config.py`:
  - `min_height_m`: 200 (paper) vs. 300 (old code) -> defaulted to 200.
  - `max_height_m`: 4500 (paper) vs. 4000 (old code) -> defaulted to 4500.
  - consensus tolerance: `tolerance_bins (2) * vertical_resolution_m (103)` = 206 m (paper's "+/-2
    vertical bins"), vs. a flat 250 m in the old code -> implemented as the bins*resolution formula.
  - consensus scoring context: computed from the same 10 detection profiles only (per the paper),
    not the full ~31-profile window (as the old code did).
  - `variance_window_bins`: 3 (paper) vs. 4 (old code) -> defaulted to 3.
  - along-track window: symmetric/inclusive +/-15 profiles (31 total, per the paper); the old
    code's slicing was actually off-by-one (30 profiles).
  - `n_simulations`: 50 (paper's calibrated value, matches the old code's own
    `PIPELINE_USAGE.md`-documented operational default) vs. 300 (old code's CLI default) -> 50.
  - Cloud screening implements the paper's literal prose (10% per-profile threshold checked
    against the profile itself and its two immediate along-track neighbors; overpass rejected if
    >60% of the window is discarded) rather than the old code's different nearest-8-neighbor
    variant.
  - Diffusion params (`n_iterations=20`, `step_size=0.22`, `kappa_percentile=90`,
    `edge_stopping_function="rational"`) matched between paper and old code; kept as-is.
- **Deliberately not ported** from the research code, as undocumented heuristics not in the
  manuscript: the `CONFIRM_SHALLOWEST` flag, the `comportamiento_similar`/`idx_decrecimiento`
  special-case heuristic, AALD reading, STRATfinder/ceilometer reference lookup, and
  `quality_status` descriptions. Don't reintroduce these without checking they're actually in the
  manuscript.
- **Optional per-case summary figure** (`src/hvg_method/visualization.py`, gated by
  `config.output.save_summary_figures`): adapted from the research code's AEBD quicklook,
  AEBD profile-cases and `plot_montecarlo_case_summary` notebooks/script, but with every overlay
  that depended on another product or on ground truth (A-ALD/A-CLA PBLH, a ceilometer/
  STRATfinder profile or reference line) dropped — see "No ground-truth comparison machinery"
  below, which still applies. matplotlib is an optional dependency (the `visualization` extra),
  only imported when the flag is on.
- **The "dijkstra" Monte Carlo variant** from the original research code (an experimental trial,
  not part of the published method) is excluded on purpose — only the "variance" method (the one
  the paper describes) is implemented here.
- **No ground-truth comparison machinery** (E-PROFILE/STRATfinder ceilometers, AALD/ACLA) — this
  tool only retrieves PBLH from ATLID at a user-given reference lat/lon. Comparison/validation
  against other instruments is out of scope for this repo.
- **No real ESA data is bundled.** EarthCARE ATLID A-EBD/A-FM products are openly accessible to
  anyone with a free ESA EO Sign In account via ESA's MAAP Explorer (see
  <https://earth.esa.int/eogateway/missions/earthcare/data>) — access is open, not restricted to
  vetted users, but ESA's data policy does not allow redistributing the products themselves, so
  none are bundled here. The example and tests both use a synthetic
  A-EBD/A-FM HDF5 generator (`examples/synthetic_data.py`) that mimics the real product's
  `ScienceData` HDF5 group layout and variable names. If extending I/O, keep `io_earthcare.py`
  reading *only* that ESA layout/variable set — don't add JAXA-layout or AALD support unless asked.
- **Output is one long-format table**: one row per detected candidate layer per case, case-level
  fields repeated, `is_selected_pblh` flags the chosen one, and a rejected case still produces
  exactly one `status="rejected"` row instead of raising out of a batch run. See the README's
  Output section for the full column reference — keep it in sync if columns change. The optional
  per-case summary figure (above) is additional, opt-in output, not a replacement for this table.

## Code style

- Variable names should read as what they represent (e.g. `height_agl_m`, `consensus_score`), not
  abbreviations carried over from the Spanish-named research code.
- Comments are rare and short — only where a manuscript section reference or a non-obvious
  invariant genuinely helps; don't add explanatory prose comments.
- Config is dataclasses in `config.py` <-> YAML in `config/default_config.yaml`; unknown keys must
  raise (`_build_section`'s `ValueError`) rather than being silently ignored — preserve that when
  adding parameters.

## Known pending items (as of the first published pass)

- `pyproject.toml`'s `Repository` URL and `CITATION.cff`'s `repository-code` are still the
  placeholder `https://github.com/<ORG_OR_USER>/HVG_method` — fill in once the user creates the
  GitHub repo (do not guess a URL).
- `CITATION.cff`'s journal/volume/DOI are `TODO` until the manuscript is actually published.
- Software authors in `CITATION.cff`, `pyproject.toml` and `LICENSE` are Onel Rodriguez-Navarro
  and Francisco Navas-Guzman (confirmed by the user); the paper's full author list is in
  `CITATION.cff`'s `preferred-citation` block only.
