# DFW Flight Trajectory Predictor

Interactive aerospace AI project that predicts where a DFW arrival aircraft will
be five minutes into the future.

In plain language: this is a mini air-traffic replay tool. Pick a DFW arrival,
scrub through the flight, and compare a basic motion predictor against an AI
predictor. The app shows the observed path, predicted future path, uncertainty
cone, validation metrics, and a clearly labeled synthetic route-drift test.

![DFW Flight Trajectory Predictor preview](docs/assets/app-screenshot.png)

![30-second DFW trajectory predictor demo](docs/assets/demo.gif)

## Recruiter Snapshot

This project is designed for aerospace software, autonomy, surveillance, and
flight-operations recruiters. It demonstrates that I can turn aircraft
trajectory data into a validated, interactive engineering tool.

What it shows:

- Aerospace domain knowledge: ADS-B-style flight state, DFW arrivals, aviation
  units, trajectory prediction, and anomaly framing.
- AI/ML value: a trained predictor estimates future position, altitude, and
  speed over a five-minute horizon.
- Engineering rigor: the app compares a basic constant-motion predictor against
  the AI model on held-out flights.
- Portfolio readiness: Streamlit dashboard, Docker support, README visuals,
  LinkedIn post draft, and resume bullets.

## Current Status

V1 uses a synthetic DFW arrivals fallback dataset. That is intentional and
clearly labeled. It allows the full product to work without private credentials
while keeping the pipeline ready for real OpenSky/traffic ADS-B data later.

Current validation headline from the generated fallback dataset:

- Best model: gradient boosting
- Mean 5-minute position error: about 1.29 nautical miles
- Improvement over basic constant-motion predictor: about 83.8%

## Project Layout

```text
dfw-flight-trajectory-predictor/
  app/streamlit_app.py
  src/dfw_trajectory/
  scripts/
  data/processed/
  artifacts/
  models/
  docs/assets/
```

## Setup

```powershell
cd "C:\Users\elija\OneDrive - UT Arlington\AI-BRAIN\outputs\code\dfw-flight-trajectory-predictor"
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## Run The Pipeline

```powershell
.\.venv\Scripts\python scripts\run_pipeline.py
```

This generates:

- `data/processed/dfw_arrivals_replay.csv`
- `data/processed/trajectory_examples.csv`
- `artifacts/metrics.csv`
- `artifacts/predictions_validation.csv`
- `artifacts/uncertainty_summary.csv`
- `artifacts/feature_importance.csv`
- `models/best_model.joblib`

## Launch The App

```powershell
.\.venv\Scripts\streamlit run app\streamlit_app.py --server.port 8503
```

Then open:

```text
http://127.0.0.1:8503
```

## Run With Docker

```powershell
docker build -t dfw-flight-trajectory-predictor .
docker run --rm -p 8503:8503 dfw-flight-trajectory-predictor
```

Then open:

```text
http://127.0.0.1:8503
```

## Refresh Portfolio Assets

After retraining or changing the dashboard, regenerate the README image and GIF:

```powershell
.\.venv\Scripts\python scripts\create_readme_assets.py
```

This writes:

- `docs/assets/app-screenshot.png`
- `docs/assets/demo.gif`

## OpenSky Upgrade Path

The project is structured so real ADS-B data can replace the fallback dataset.
The intended upgrade path is:

1. Create or use an OpenSky account.
2. Request historical access if needed.
3. Use the `traffic` Python library or OpenSky exports to query DFW arrivals.
4. Normalize the export to match `data/processed/dfw_arrivals_replay.csv`.
5. Rerun the existing pipeline.

See `docs/data_sources.md` for notes.

## Resume Bullet

Built a DFW flight trajectory prediction dashboard using Python, scikit-learn,
and Streamlit to replay ADS-B-style arrival tracks, forecast five-minute future
aircraft state, compare AI predictions against a constant-motion baseline, and
visualize uncertainty plus synthetic route-drift anomaly scoring.
