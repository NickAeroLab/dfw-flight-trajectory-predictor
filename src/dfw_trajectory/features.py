from __future__ import annotations

import math

import numpy as np
import pandas as pd

from dfw_trajectory.config import FEATURE_COLUMNS, HORIZON_STEPS, PREDICTION_HORIZON_MIN, TARGET_COLUMNS


def _angle_features(deg: float) -> tuple[float, float]:
    rad = math.radians(float(deg))
    return math.sin(rad), math.cos(rad)


def _baseline_endpoint(row: pd.Series, horizon_min: float = PREDICTION_HORIZON_MIN) -> dict[str, float]:
    track_rad = math.radians(float(row["track_deg"]))
    speed_nm_per_min = float(row["groundspeed_kt"]) / 60.0
    return {
        "baseline_x_nm": float(row["x_nm"]) + speed_nm_per_min * math.sin(track_rad) * horizon_min,
        "baseline_y_nm": float(row["y_nm"]) + speed_nm_per_min * math.cos(track_rad) * horizon_min,
        "baseline_altitude_ft": float(row["altitude_ft"]) + float(row["vertical_rate_fpm"]) * horizon_min,
        "baseline_groundspeed_kt": float(row["groundspeed_kt"]),
    }


def build_feature_row(flight: pd.DataFrame, row_position: int) -> dict[str, float]:
    current = flight.iloc[row_position]
    past = flight.iloc[max(0, row_position - 3)]
    elapsed_min = max((float(current["seconds_from_start"]) - float(past["seconds_from_start"])) / 60.0, 0.5)
    track_sin, track_cos = _angle_features(float(current["track_deg"]))
    bearing_sin, bearing_cos = _angle_features(float(current["bearing_to_dfw_deg"]))

    return {
        "x_nm": float(current["x_nm"]),
        "y_nm": float(current["y_nm"]),
        "altitude_ft": float(current["altitude_ft"]),
        "groundspeed_kt": float(current["groundspeed_kt"]),
        "vertical_rate_fpm": float(current["vertical_rate_fpm"]),
        "track_sin": track_sin,
        "track_cos": track_cos,
        "distance_to_dfw_nm": float(current["distance_to_dfw_nm"]),
        "bearing_to_dfw_sin": bearing_sin,
        "bearing_to_dfw_cos": bearing_cos,
        "recent_dx_nm_per_min": (float(current["x_nm"]) - float(past["x_nm"])) / elapsed_min,
        "recent_dy_nm_per_min": (float(current["y_nm"]) - float(past["y_nm"])) / elapsed_min,
        "recent_dalt_ft_per_min": (float(current["altitude_ft"]) - float(past["altitude_ft"])) / elapsed_min,
        "recent_dspeed_kt_per_min": (float(current["groundspeed_kt"]) - float(past["groundspeed_kt"])) / elapsed_min,
    }


def build_training_examples(flights: pd.DataFrame) -> pd.DataFrame:
    examples: list[dict[str, object]] = []
    for flight_id, flight in flights.sort_values(["flight_id", "step"]).groupby("flight_id", sort=True):
        flight = flight.reset_index(drop=True)
        if len(flight) <= HORIZON_STEPS + 3:
            continue

        for row_position in range(3, len(flight) - HORIZON_STEPS):
            current = flight.iloc[row_position]
            future = flight.iloc[row_position + HORIZON_STEPS]
            feature_row = build_feature_row(flight, row_position)
            baseline = _baseline_endpoint(current)
            examples.append(
                {
                    "flight_id": flight_id,
                    "step": int(current["step"]),
                    "future_step": int(future["step"]),
                    "route_label": current["route_label"],
                    "aircraft_type": current["aircraft_type"],
                    "source": current["source"],
                    **feature_row,
                    "future_x_nm": float(future["x_nm"]),
                    "future_y_nm": float(future["y_nm"]),
                    "future_altitude_ft": float(future["altitude_ft"]),
                    "future_groundspeed_kt": float(future["groundspeed_kt"]),
                    **baseline,
                }
            )

    return pd.DataFrame(examples)


def interpolate_path(
    start_x_nm: float,
    start_y_nm: float,
    start_altitude_ft: float,
    end_x_nm: float,
    end_y_nm: float,
    end_altitude_ft: float,
    n_points: int = HORIZON_STEPS + 1,
) -> pd.DataFrame:
    fraction = np.linspace(0.0, 1.0, n_points)
    return pd.DataFrame(
        {
            "minutes_ahead": fraction * PREDICTION_HORIZON_MIN,
            "x_nm": start_x_nm + (end_x_nm - start_x_nm) * fraction,
            "y_nm": start_y_nm + (end_y_nm - start_y_nm) * fraction,
            "altitude_ft": start_altitude_ft + (end_altitude_ft - start_altitude_ft) * fraction,
        }
    )


def feature_frame(examples: pd.DataFrame) -> pd.DataFrame:
    return examples[FEATURE_COLUMNS].copy()


def target_frame(examples: pd.DataFrame) -> pd.DataFrame:
    return examples[TARGET_COLUMNS].copy()
