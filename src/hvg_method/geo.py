"""Small geodesy helpers (no pyproj/cartopy dependency)."""
from __future__ import annotations

from math import atan2, cos, radians, sin, sqrt

import numpy as np

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two points, in kilometres."""
    lat1, lon1, lat2, lon2 = map(radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return EARTH_RADIUS_KM * 2 * atan2(sqrt(a), sqrt(1 - a))


def closest_profile_index(ref_lat: float, ref_lon: float, lats: np.ndarray, lons: np.ndarray) -> tuple[int, float]:
    """Index of the (lats, lons) entry closest to (ref_lat, ref_lon), and its distance in km."""
    lat1, lon1 = radians(ref_lat), radians(ref_lon)
    lat2 = np.radians(np.asarray(lats, dtype=float))
    lon2 = np.radians(np.asarray(lons, dtype=float))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    distances_km = EARTH_RADIUS_KM * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    idx = int(np.argmin(distances_km))
    return idx, float(distances_km[idx])
