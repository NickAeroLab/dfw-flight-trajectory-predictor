from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor

from dfw_trajectory.config import FEATURE_COLUMNS, MODELS_DIR, TARGET_COLUMNS
from dfw_trajectory.features import feature_frame, target_frame


def split_by_flight(examples: pd.DataFrame, test_fraction: float = 0.25) -> tuple[pd.DataFrame, pd.DataFrame]:
    flight_ids = sorted(examples["flight_id"].unique())
    n_test = max(1, int(round(len(flight_ids) * test_fraction)))
    test_flights = set(flight_ids[-n_test:])
    train = examples[~examples["flight_id"].isin(test_flights)].copy()
    test = examples[examples["flight_id"].isin(test_flights)].copy()
    return train, test


def model_candidates() -> dict[str, object]:
    return {
        "gradient_boosting": MultiOutputRegressor(
            GradientBoostingRegressor(random_state=42, n_estimators=160, max_depth=3, learning_rate=0.055)
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=220,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
        ),
    }


def _position_error_nm(actual_x: np.ndarray, actual_y: np.ndarray, pred_x: np.ndarray, pred_y: np.ndarray) -> np.ndarray:
    return np.hypot(actual_x - pred_x, actual_y - pred_y)


def evaluate_predictions(examples: pd.DataFrame, pred: np.ndarray, model_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    actual = examples[TARGET_COLUMNS].to_numpy(dtype=float)
    baseline = examples[
        ["baseline_x_nm", "baseline_y_nm", "baseline_altitude_ft", "baseline_groundspeed_kt"]
    ].to_numpy(dtype=float)

    rows = []
    prediction_rows = examples[
        ["flight_id", "step", "future_step", "route_label", "aircraft_type", "source", *FEATURE_COLUMNS, *TARGET_COLUMNS]
    ].copy()

    for prefix, values in [("ai", pred), ("baseline", baseline)]:
        position_error = _position_error_nm(actual[:, 0], actual[:, 1], values[:, 0], values[:, 1])
        altitude_error = np.abs(actual[:, 2] - values[:, 2])
        speed_error = np.abs(actual[:, 3] - values[:, 3])
        rows.extend(
            [
                {
                    "model": model_name if prefix == "ai" else "constant_motion_baseline",
                    "metric": "mean_position_error_nm",
                    "value": float(position_error.mean()),
                },
                {
                    "model": model_name if prefix == "ai" else "constant_motion_baseline",
                    "metric": "median_position_error_nm",
                    "value": float(np.median(position_error)),
                },
                {
                    "model": model_name if prefix == "ai" else "constant_motion_baseline",
                    "metric": "mean_altitude_error_ft",
                    "value": float(altitude_error.mean()),
                },
                {
                    "model": model_name if prefix == "ai" else "constant_motion_baseline",
                    "metric": "mean_speed_error_kt",
                    "value": float(speed_error.mean()),
                },
            ]
        )

        prediction_rows[f"{prefix}_future_x_nm"] = values[:, 0]
        prediction_rows[f"{prefix}_future_y_nm"] = values[:, 1]
        prediction_rows[f"{prefix}_future_altitude_ft"] = values[:, 2]
        prediction_rows[f"{prefix}_future_groundspeed_kt"] = values[:, 3]
        prediction_rows[f"{prefix}_position_error_nm"] = position_error
        prediction_rows[f"{prefix}_altitude_error_ft"] = altitude_error
        prediction_rows[f"{prefix}_speed_error_kt"] = speed_error

    return pd.DataFrame(rows), prediction_rows


def train_and_select_model(examples: pd.DataFrame) -> dict[str, object]:
    train, test = split_by_flight(examples)
    x_train = feature_frame(train)
    y_train = target_frame(train)
    x_test = feature_frame(test)

    all_metric_frames: list[pd.DataFrame] = []
    all_prediction_frames: list[pd.DataFrame] = []
    trained: dict[str, object] = {}

    for model_name, model in model_candidates().items():
        model.fit(x_train, y_train)
        trained[model_name] = model
        pred = model.predict(x_test)
        metrics, predictions = evaluate_predictions(test, pred, model_name)
        all_metric_frames.append(metrics)
        predictions["candidate_model"] = model_name
        all_prediction_frames.append(predictions)

    metrics_all = pd.concat(all_metric_frames, ignore_index=True)
    candidate_scores = (
        metrics_all[metrics_all["metric"].eq("mean_position_error_nm")]
        .sort_values("value", ascending=True)
        .reset_index(drop=True)
    )
    best_name = str(candidate_scores.iloc[0]["model"])
    best_model = trained[best_name]

    best_predictions = [frame for frame in all_prediction_frames if frame["candidate_model"].iloc[0] == best_name][0]
    baseline_error = float(
        best_predictions["baseline_position_error_nm"].mean()
    )
    ai_error = float(best_predictions["ai_position_error_nm"].mean())
    improvement_pct = 100.0 * (baseline_error - ai_error) / baseline_error if baseline_error > 0 else 0.0

    uncertainty = pd.DataFrame(
        [
            {
                "model": best_name,
                "q90_position_error_nm": float(best_predictions["ai_position_error_nm"].quantile(0.90)),
                "q95_position_error_nm": float(best_predictions["ai_position_error_nm"].quantile(0.95)),
                "mean_position_error_nm": ai_error,
                "baseline_mean_position_error_nm": baseline_error,
                "baseline_improvement_pct": improvement_pct,
            }
        ]
    )

    feature_importance = _feature_importance(best_model, best_name)

    return {
        "model": best_model,
        "name": best_name,
        "feature_columns": FEATURE_COLUMNS,
        "target_columns": TARGET_COLUMNS,
        "train_examples": train,
        "test_examples": test,
        "metrics": metrics_all,
        "predictions": pd.concat(all_prediction_frames, ignore_index=True),
        "best_predictions": best_predictions,
        "uncertainty": uncertainty,
        "feature_importance": feature_importance,
    }


def _feature_importance(model: object, model_name: str) -> pd.DataFrame:
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "estimators_"):
        importances = np.mean([est.feature_importances_ for est in model.estimators_], axis=0)
    else:
        importances = np.zeros(len(FEATURE_COLUMNS))

    total = float(importances.sum())
    if total > 0:
        importances = importances / total

    return pd.DataFrame({"feature": FEATURE_COLUMNS, "importance": importances, "model": model_name}).sort_values(
        "importance", ascending=False
    )


def save_model_bundle(bundle: dict[str, object]) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    q95 = float(bundle["uncertainty"]["q95_position_error_nm"].iloc[0])
    model_payload = {
        "model": bundle["model"],
        "name": bundle["name"],
        "feature_columns": bundle["feature_columns"],
        "target_columns": bundle["target_columns"],
        "q95_position_error_nm": q95,
    }
    joblib.dump(model_payload, MODELS_DIR / "best_model.joblib")
