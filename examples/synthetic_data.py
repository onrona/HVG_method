"""Builds a synthetic ATLID A-EBD/A-FM overpass pair for the example and the
test suite.

Real EarthCARE products are distributed through ESA's MAAP platform under
ESA/JAXA's own data policy and cannot be redistributed here. This generator
produces files with the same HDF5 layout and variable names as the real
A-EBD/A-FM products, built from an idealized two-layer aerosol backscatter
profile (a well-mixed boundary layer below a known, prescribed PBLH, and a
cleaner free troposphere above it) plus Gaussian measurement noise -- enough
to exercise every stage of the HVG pipeline end to end.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import h5py
import numpy as np

SECONDS_PER_DAY = 86400
_EPOCH_2000 = dt.datetime(2000, 1, 1)


def _write_science_data(path: Path, variables: dict[str, np.ndarray]) -> None:
    with h5py.File(path, "w") as h5_file:
        group = h5_file.create_group("ScienceData")
        for name, array in variables.items():
            group.create_dataset(name, data=array)


def generate_synthetic_overpass(
    output_dir: str | Path,
    orbit_frame: str = "05385B",
    sensing_start: dt.datetime = dt.datetime(2025, 5, 10, 1, 0, 0),
    n_profiles: int = 41,
    n_levels: int = 130,
    max_height_agl_m: float = 8000.0,
    pblh_true_m: float = 1800.0,
    station_lat: float = 52.3,
    station_lon: float = 4.8,
    surface_elevation_m: float = 5.0,
    mixed_layer_backscatter: float = 3.0e-7,
    free_troposphere_backscatter: float = 4.0e-8,
    relative_noise_std: float = 0.15,
    seed: int = 0,
) -> tuple[Path, Path]:
    """Write a synthetic (A-EBD, A-FM) file pair and return their paths.

    The along-track track runs north-south (as real ATLID tracks do over
    Europe) at ~1 km profile spacing, centred on ``(station_lat,
    station_lon)``. The PBLH varies smoothly along the track around
    ``pblh_true_m`` so the consensus/Monte Carlo stages have something
    non-trivial to resolve.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    center = n_profiles // 2
    km_per_degree_lat = 111.0
    latitude = station_lat + (np.arange(n_profiles) - center) * (1.0 / km_per_degree_lat)
    longitude = np.full(n_profiles, station_lon)
    elevation = np.full(n_profiles, surface_elevation_m)

    height_agl = np.linspace(0.0, max_height_agl_m, n_levels)
    height_asl = np.tile(height_agl, (n_profiles, 1)) + elevation[:, np.newaxis]

    along_track_index = np.arange(n_profiles) - center
    pblh_profile_m = pblh_true_m + 150.0 * np.sin(along_track_index / 8.0)

    backscatter = np.empty((n_profiles, n_levels), dtype=float)
    for i, pblh_i in enumerate(pblh_profile_m):
        transition = 1.0 / (1.0 + np.exp((height_agl - pblh_i) / 60.0))
        clean_profile = free_troposphere_backscatter + (mixed_layer_backscatter - free_troposphere_backscatter) * transition
        noise = rng.normal(loc=0.0, scale=relative_noise_std * clean_profile)
        backscatter[i] = np.clip(clean_profile + noise, 1e-9, None)

    uncertainty = relative_noise_std * backscatter

    time_seconds = np.array(
        [(sensing_start - _EPOCH_2000).total_seconds() + i * 0.14 for i in range(n_profiles)]
    )
    sensing_end = sensing_start + dt.timedelta(seconds=n_profiles * 0.14 + 60.0)

    stem = f"ECA_EXAE_ATL_{{product}}_2A_{sensing_start:%Y%m%dT%H%M%S}Z_{sensing_end:%Y%m%dT%H%M%S}Z_{orbit_frame}.h5"
    aebd_path = output_dir / stem.format(product="EBD")
    afm_path = output_dir / stem.format(product="FM_")

    _write_science_data(
        aebd_path,
        {
            "latitude": latitude,
            "longitude": longitude,
            "elevation": elevation,
            "height": height_asl,
            "time": time_seconds,
            "mie_total_attenuated_backscatter_355nm": backscatter,
            "mie_total_attenuated_backscatter_355nm_error": uncertainty,
        },
    )
    _write_science_data(
        afm_path,
        {
            "featuremask": np.zeros((n_profiles, n_levels), dtype=np.int8),
            "height": height_asl,
            "surface_elevation": elevation,
            "time": time_seconds,
        },
    )
    return aebd_path, afm_path


if __name__ == "__main__":
    aebd, afm = generate_synthetic_overpass(Path(__file__).resolve().parent / "data")
    print(f"Wrote {aebd}")
    print(f"Wrote {afm}")
