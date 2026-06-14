from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from dfw_trajectory.config import ARTIFACTS_DIR, PROCESSED_DIR, ensure_project_dirs
from dfw_trajectory.features import build_training_examples
from dfw_trajectory.modeling import save_model_bundle, train_and_select_model
from dfw_trajectory.synthetic import generate_synthetic_dfw_arrivals


def run_pipeline(n_flights: int, seed: int) -> None:
    ensure_project_dirs()
    flights = generate_synthetic_dfw_arrivals(n_flights=n_flights, seed=seed)
    examples = build_training_examples(flights)
    bundle = train_and_select_model(examples)

    flights.to_csv(PROCESSED_DIR / "dfw_arrivals_replay.csv", index=False)
    examples.to_csv(PROCESSED_DIR / "trajectory_examples.csv", index=False)
    bundle["train_examples"].to_csv(PROCESSED_DIR / "train_examples.csv", index=False)
    bundle["test_examples"].to_csv(PROCESSED_DIR / "test_examples.csv", index=False)
    bundle["metrics"].to_csv(ARTIFACTS_DIR / "metrics.csv", index=False)
    bundle["predictions"].to_csv(ARTIFACTS_DIR / "predictions_validation.csv", index=False)
    bundle["best_predictions"].to_csv(ARTIFACTS_DIR / "best_model_predictions.csv", index=False)
    bundle["uncertainty"].to_csv(ARTIFACTS_DIR / "uncertainty_summary.csv", index=False)
    bundle["feature_importance"].to_csv(ARTIFACTS_DIR / "feature_importance.csv", index=False)
    save_model_bundle(bundle)

    best_name = bundle["name"]
    uncertainty = bundle["uncertainty"].iloc[0]
    print(f"Generated {len(flights):,} ADS-B-like replay rows across {flights['flight_id'].nunique()} DFW arrivals.")
    print(f"Built {len(examples):,} supervised 5-minute prediction examples.")
    print(f"Best model: {best_name}")
    print(f"Mean 5-minute position error: {uncertainty['mean_position_error_nm']:.2f} nm")
    print(f"Improvement over constant-motion baseline: {uncertainty['baseline_improvement_pct']:.1f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DFW flight trajectory predictor artifacts.")
    parser.add_argument("--n-flights", type=int, default=84)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_pipeline(n_flights=args.n_flights, seed=args.seed)


if __name__ == "__main__":
    main()
