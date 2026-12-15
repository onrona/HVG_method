"""Reading ESA EarthCARE ATLID A-EBD (attenuated backscatter) and A-FM
(feature mask) products.

Only the ESA HDF5 layout is supported (either a bare ``.h5`` file or one
zipped inside a ``.ZIP``/``.zip`` archive, as distributed through ESA's MAAP
platform), and only the variables the HVG retrieval actually needs.
"""
from __future__ import annotations

import datetime as dt
import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import xarray as xr

_EPOCH_2000 = dt.datetime(2000, 1, 1)

# ESA EarthCARE product filenames end in "..._<sensing_start>Z_<sensing_end>Z_
# <orbit><frame>.h5" (or ".ZIP"/".zip" around an inner .h5 of the same stem),
# e.g. "ECA_EXAE_ATL_EBD_2A_20250510T010000Z_20250510T024500Z_05385B.h5".
_ORBIT_FRAME_RE = re.compile(r"_(\d{5})([A-H])(?:\.ZIP)?\.(?:h5|zip)$", re.IGNORECASE)
_TIMESTAMP_RE = re.compile(r"(\d{8}T\d{6})Z")


def seconds_since_2000_to_datetime(seconds: float) -> dt.datetime:
    """EarthCARE/ATLID time variables are seconds since 2000-01-01T00:00:00."""
    return _EPOCH_2000 + dt.timedelta(seconds=float(seconds))


def parse_orbit_and_frame(path: str | Path) -> str | None:
    """"<orbit><frame>" (e.g. "5385B") from a standard ESA filename, or None."""
    match = _ORBIT_FRAME_RE.search(Path(path).name)
    if match is None:
        return None
    orbit_number, frame = match.groups()
    return f"{int(orbit_number)}{frame}"


def parse_sensing_start(path: str | Path) -> dt.datetime | None:
    """Sensing-start timestamp from a standard ESA filename, or None."""
    match = _TIMESTAMP_RE.search(Path(path).name)
    if match is None:
        return None
    return dt.datetime.strptime(match.group(1), "%Y%m%dT%H%M%S")


def _read_science_data(path: str | Path) -> xr.Dataset:
    """Read the 'ScienceData' HDF5 group of an ESA EarthCARE product file."""
    path = Path(path)

    def _to_dataset(h5_file: h5py.File) -> xr.Dataset:
        variables = {}
        for name, item in h5_file["ScienceData"].items():
            variables[name] = item[()] if item.shape == () else (item.dims, item[:])
        return xr.Dataset(variables)

    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            h5_names = [n for n in archive.namelist() if n.lower().endswith(".h5")]
            if not h5_names:
                raise ValueError(f"No .h5 member found inside {path}")
            with archive.open(h5_names[0]) as member:
                with h5py.File(io.BytesIO(member.read())) as h5_file:
                    return _to_dataset(h5_file)
    with h5py.File(path) as h5_file:
        return _to_dataset(h5_file)


@dataclass
class AEBDData:
    """ATLID A-EBD attenuated-backscatter product, as needed for HVG."""

    path: Path
    orbit_frame: str | None
    sensing_start: dt.datetime | None
    latitude: np.ndarray  # (n_profiles,)
    longitude: np.ndarray  # (n_profiles,)
    elevation_m: np.ndarray  # (n_profiles,) surface elevation, a.s.l.
    height_asl_m: np.ndarray  # (n_profiles, n_levels)
    time: np.ndarray  # (n_profiles,) of datetime.datetime
    backscatter: np.ndarray  # (n_profiles, n_levels), sr^-1 m^-1
    backscatter_uncertainty: np.ndarray  # (n_profiles, n_levels), sr^-1 m^-1


@dataclass
class AFMData:
    """ATLID A-FM feature-mask product, used only for cloud screening."""

    featuremask: np.ndarray  # (n_profiles, n_levels)
    height_asl_m: np.ndarray  # (n_profiles, n_levels)
    elevation_m: np.ndarray  # (n_profiles,)


def read_aebd(path: str | Path) -> AEBDData:
    path = Path(path)
    dataset = _read_science_data(path)
    time = np.array([seconds_since_2000_to_datetime(t) for t in dataset["time"].values])
    return AEBDData(
        path=path,
        orbit_frame=parse_orbit_and_frame(path),
        sensing_start=parse_sensing_start(path),
        latitude=dataset["latitude"].values,
        longitude=dataset["longitude"].values,
        elevation_m=dataset["elevation"].values,
        height_asl_m=dataset["height"].values,
        time=time,
        backscatter=dataset["mie_total_attenuated_backscatter_355nm"].values,
        backscatter_uncertainty=dataset["mie_total_attenuated_backscatter_355nm_error"].values,
    )


def read_afm(path: str | Path) -> AFMData:
    dataset = _read_science_data(path)
    return AFMData(
        featuremask=dataset["featuremask"].values,
        height_asl_m=dataset["height"].values,
        elevation_m=dataset["surface_elevation"].values,
    )
