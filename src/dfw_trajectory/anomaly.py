from __future__ import annotations

import math

from dfw_trajectory.config import PREDICTION_HORIZON_MIN
from dfw_trajectory.geo import cross_track_unit


def synthetic_route_drift(
    predicted_x_nm: float,
    predicted_y_nm: float,
    track_deg: float,
    q95_position_error_nm: float,
    drift_nm: float = 6.0,
) -> dict[str, float | str]:
    unit_x, unit_y = cross_track_unit(track_deg)
    anomaly_x = predicted_x_nm + unit_x * drift_nm
    anomaly_y = predicted_y_nm + unit_y * drift_nm
    score = drift_nm / max(q95_position_error_nm, 0.1)
    if score >= 2.0:
        label = "high synthetic drift"
    elif score >= 1.2:
        label = "moderate synthetic drift"
    else:
        label = "inside expected band"

    return {
        "minutes_ahead": PREDICTION_HORIZON_MIN,
        "synthetic_x_nm": anomaly_x,
        "synthetic_y_nm": anomaly_y,
        "synthetic_drift_nm": drift_nm,
        "anomaly_score": score,
        "label": label,
    }
