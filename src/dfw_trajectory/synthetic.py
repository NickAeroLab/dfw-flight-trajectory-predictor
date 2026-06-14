from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from dfw_trajectory.config import DFW_FIELD_ELEVATION_FT, FLIGHT_COLUMNS, STEP_SECONDS
from dfw_trajectory.geo import bearing_from_xy, bearing_to_origin, distance_nm, local_to_latlon, offset_along_bearing


ROUTES = [
    ("NW arrival", 315, "B738"),
    ("NE arrival", 45, "A320"),
    ("SE arrival", 135, "B739"),
    ("SW arrival", 225, "A321"),
]


def _bezier(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, t: np.ndarray) -> np.ndarray:
    return ((1 - t) ** 2)[:, None] * p0 + (2 * (1 - t) * t)[:, None] * p1 + (t**2)[:, None] * p2


def generate_synthetic_dfw_arrivals(
    n_flights: int = 84,
    seed: int = 42,
    start_time: datetime | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start_time = start_time or datetime(2026, 6, 13, 12, 0, 0)
    rows: list[dict[str, object]] = []

    for flight_index in range(n_flights):
        route_label, bearing_deg, aircraft_type = ROUTES[flight_index % len(ROUTES)]
        flight_id = f"DFW{flight_index + 1:04d}"
        distance_start = rng.uniform(95, 145)
        p0 = np.array(offset_along_bearing(distance_start, bearing_deg))

        final_offset_bearing = 180 if route_label in {"NW arrival", "NE arrival"} else 360
        p2 = np.array(offset_along_bearing(rng.uniform(2.0, 5.0), final_offset_bearing))
        p2 += rng.normal(0.0, 0.25, size=2)

        turn_bias = rng.uniform(-35, 35)
        p1 = np.array(offset_along_bearing(distance_start * rng.uniform(0.35, 0.55), bearing_deg + turn_bias))

        n_steps = int(rng.integers(54, 70))
        t = np.linspace(0.0, 1.0, n_steps)
        xy = _bezier(p0, p1, p2, t)
        xy += rng.normal(0.0, 0.08, size=xy.shape)

        cruise_alt = rng.uniform(30000, 39000)
        final_alt = DFW_FIELD_ELEVATION_FT + rng.uniform(800, 1800)
        altitude = final_alt + (cruise_alt - final_alt) * (1 - t) ** 1.55
        altitude += rng.normal(0.0, 80, size=n_steps)
        altitude = np.maximum(altitude, DFW_FIELD_ELEVATION_FT + 500)

        initial_speed = rng.uniform(420, 485)
        final_speed = rng.uniform(145, 175)
        groundspeed = final_speed + (initial_speed - final_speed) * (1 - t) ** 0.85
        groundspeed += rng.normal(0.0, 4.0, size=n_steps)
        groundspeed = np.clip(groundspeed, 130, 500)

        flight_start = start_time + timedelta(minutes=flight_index * 7)

        for step in range(n_steps):
            x_nm, y_nm = float(xy[step, 0]), float(xy[step, 1])
            lat, lon = local_to_latlon(x_nm, y_nm)

            if step == 0:
                dx = float(xy[1, 0] - xy[0, 0])
                dy = float(xy[1, 1] - xy[0, 1])
                dalt = float(altitude[1] - altitude[0])
            else:
                dx = float(xy[step, 0] - xy[step - 1, 0])
                dy = float(xy[step, 1] - xy[step - 1, 1])
                dalt = float(altitude[step] - altitude[step - 1])

            vertical_rate_fpm = dalt / (STEP_SECONDS / 60.0)
            track_deg = bearing_from_xy(dx, dy)

            rows.append(
                {
                    "flight_id": flight_id,
                    "timestamp": (flight_start + timedelta(seconds=step * STEP_SECONDS)).isoformat(),
                    "seconds_from_start": step * STEP_SECONDS,
                    "step": step,
                    "latitude": lat,
                    "longitude": lon,
                    "x_nm": x_nm,
                    "y_nm": y_nm,
                    "distance_to_dfw_nm": distance_nm(x_nm, y_nm),
                    "bearing_to_dfw_deg": bearing_to_origin(x_nm, y_nm),
                    "altitude_ft": float(altitude[step]),
                    "groundspeed_kt": float(groundspeed[step]),
                    "vertical_rate_fpm": float(vertical_rate_fpm),
                    "track_deg": float(track_deg),
                    "phase": "arrival",
                    "route_label": route_label,
                    "aircraft_type": aircraft_type,
                    "source": "synthetic_dfw_arrivals_fallback",
                }
            )

    return pd.DataFrame(rows, columns=FLIGHT_COLUMNS)
