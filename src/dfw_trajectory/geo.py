from __future__ import annotations

import math

import numpy as np

from dfw_trajectory.config import DFW_LAT, DFW_LON


EARTH_RADIUS_NM = 3440.065


def local_to_latlon(x_nm: float, y_nm: float, lat0: float = DFW_LAT, lon0: float = DFW_LON) -> tuple[float, float]:
    lat = lat0 + y_nm / 60.0
    lon = lon0 + x_nm / (60.0 * math.cos(math.radians(lat0)))
    return lat, lon


def latlon_to_local(lat: float, lon: float, lat0: float = DFW_LAT, lon0: float = DFW_LON) -> tuple[float, float]:
    y_nm = (lat - lat0) * 60.0
    x_nm = (lon - lon0) * 60.0 * math.cos(math.radians(lat0))
    return x_nm, y_nm


def bearing_from_xy(dx_nm: float, dy_nm: float) -> float:
    return (math.degrees(math.atan2(dx_nm, dy_nm)) + 360.0) % 360.0


def bearing_to_origin(x_nm: float, y_nm: float) -> float:
    return bearing_from_xy(-x_nm, -y_nm)


def distance_nm(x_nm: float, y_nm: float) -> float:
    return float(np.hypot(x_nm, y_nm))


def offset_along_bearing(distance_nm_value: float, bearing_deg: float) -> tuple[float, float]:
    bearing_rad = math.radians(bearing_deg)
    x_nm = distance_nm_value * math.sin(bearing_rad)
    y_nm = distance_nm_value * math.cos(bearing_rad)
    return x_nm, y_nm


def cross_track_unit(track_deg: float) -> tuple[float, float]:
    track_rad = math.radians(track_deg + 90.0)
    return math.sin(track_rad), math.cos(track_rad)
