from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"
DOCS_ASSETS_DIR = PROJECT_ROOT / "docs" / "assets"

DFW_LAT = 32.8998
DFW_LON = -97.0403
DFW_FIELD_ELEVATION_FT = 607

STEP_SECONDS = 30
PREDICTION_HORIZON_MIN = 5
HORIZON_STEPS = int(PREDICTION_HORIZON_MIN * 60 / STEP_SECONDS)

FLIGHT_COLUMNS = [
    "flight_id",
    "timestamp",
    "seconds_from_start",
    "step",
    "latitude",
    "longitude",
    "x_nm",
    "y_nm",
    "distance_to_dfw_nm",
    "bearing_to_dfw_deg",
    "altitude_ft",
    "groundspeed_kt",
    "vertical_rate_fpm",
    "track_deg",
    "phase",
    "route_label",
    "aircraft_type",
    "source",
]

FEATURE_COLUMNS = [
    "x_nm",
    "y_nm",
    "altitude_ft",
    "groundspeed_kt",
    "vertical_rate_fpm",
    "track_sin",
    "track_cos",
    "distance_to_dfw_nm",
    "bearing_to_dfw_sin",
    "bearing_to_dfw_cos",
    "recent_dx_nm_per_min",
    "recent_dy_nm_per_min",
    "recent_dalt_ft_per_min",
    "recent_dspeed_kt_per_min",
]

TARGET_COLUMNS = [
    "future_x_nm",
    "future_y_nm",
    "future_altitude_ft",
    "future_groundspeed_kt",
]


def ensure_project_dirs() -> None:
    for path in [RAW_DIR, PROCESSED_DIR, ARTIFACTS_DIR, FIGURES_DIR, MODELS_DIR, DOCS_ASSETS_DIR]:
        path.mkdir(parents=True, exist_ok=True)
