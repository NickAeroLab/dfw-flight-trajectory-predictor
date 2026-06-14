from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from dfw_trajectory.anomaly import synthetic_route_drift
from dfw_trajectory.config import (
    ARTIFACTS_DIR,
    DFW_LAT,
    DFW_LON,
    FEATURE_COLUMNS,
    HORIZON_STEPS,
    MODELS_DIR,
    PREDICTION_HORIZON_MIN,
    PROCESSED_DIR,
)
from dfw_trajectory.features import interpolate_path
from dfw_trajectory.geo import cross_track_unit, local_to_latlon


st.set_page_config(page_title="DFW Flight Trajectory Predictor", layout="wide")


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    flights = load_csv(PROCESSED_DIR / "dfw_arrivals_replay.csv")
    examples = load_csv(PROCESSED_DIR / "trajectory_examples.csv")
    metrics = load_csv(ARTIFACTS_DIR / "metrics.csv")
    uncertainty = load_csv(ARTIFACTS_DIR / "uncertainty_summary.csv")
    feature_importance = load_csv(ARTIFACTS_DIR / "feature_importance.csv")
    return flights, examples, metrics, uncertainty, feature_importance


@st.cache_resource
def load_model() -> dict[str, object] | None:
    model_path = MODELS_DIR / "best_model.joblib"
    if not model_path.exists():
        return None
    return joblib.load(model_path)


def make_future_table(current: pd.Series, pred: np.ndarray, row: pd.Series) -> pd.DataFrame:
    path = interpolate_path(
        float(current["x_nm"]),
        float(current["y_nm"]),
        float(current["altitude_ft"]),
        float(pred[0]),
        float(pred[1]),
        float(pred[2]),
        n_points=6,
    )
    path["groundspeed_kt"] = np.linspace(float(current["groundspeed_kt"]), float(pred[3]), len(path))
    lat_lon = path.apply(lambda r: local_to_latlon(float(r["x_nm"]), float(r["y_nm"])), axis=1)
    path["latitude"] = [value[0] for value in lat_lon]
    path["longitude"] = [value[1] for value in lat_lon]
    path["baseline_x_nm"] = np.linspace(float(current["x_nm"]), float(row["baseline_x_nm"]), len(path))
    path["baseline_y_nm"] = np.linspace(float(current["y_nm"]), float(row["baseline_y_nm"]), len(path))
    return path[
        ["minutes_ahead", "latitude", "longitude", "altitude_ft", "groundspeed_kt", "x_nm", "y_nm", "baseline_x_nm", "baseline_y_nm"]
    ]


def range_ring(radius_nm: float) -> tuple[list[float], list[float]]:
    angle = np.linspace(0, 2 * np.pi, 180)
    return (radius_nm * np.cos(angle)).tolist(), (radius_nm * np.sin(angle)).tolist()


def uncertainty_cone(
    start_x: float,
    start_y: float,
    end_x: float,
    end_y: float,
    track_deg: float,
    radius_nm: float,
) -> tuple[list[float], list[float]]:
    unit_x, unit_y = cross_track_unit(track_deg)
    return (
        [start_x, end_x + unit_x * radius_nm, end_x - unit_x * radius_nm, start_x],
        [start_y, end_y + unit_y * radius_nm, end_y - unit_y * radius_nm, start_y],
    )


def build_map_figure(
    flight: pd.DataFrame,
    example_row: pd.Series,
    pred: np.ndarray,
    q95_nm: float,
    show_anomaly: bool,
) -> go.Figure:
    current_step = int(example_row["step"])
    future_step = int(example_row["future_step"])
    observed = flight[flight["step"].le(current_step)]
    future_actual = flight[(flight["step"].ge(current_step)) & (flight["step"].le(future_step))]
    current = observed.iloc[-1]

    ai_path = interpolate_path(
        float(current["x_nm"]),
        float(current["y_nm"]),
        float(current["altitude_ft"]),
        float(pred[0]),
        float(pred[1]),
        float(pred[2]),
    )
    baseline_path = interpolate_path(
        float(current["x_nm"]),
        float(current["y_nm"]),
        float(current["altitude_ft"]),
        float(example_row["baseline_x_nm"]),
        float(example_row["baseline_y_nm"]),
        float(example_row["baseline_altitude_ft"]),
    )
    cone_x, cone_y = uncertainty_cone(
        float(current["x_nm"]),
        float(current["y_nm"]),
        float(pred[0]),
        float(pred[1]),
        float(current["track_deg"]),
        q95_nm,
    )

    fig = go.Figure()

    for radius in [20, 40, 60, 80, 100, 120]:
        ring_x, ring_y = range_ring(radius)
        fig.add_trace(
            go.Scatter(
                x=ring_x,
                y=ring_y,
                mode="lines",
                line=dict(color="rgba(110, 231, 255, 0.11)", width=1),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    fig.add_trace(
        go.Scatter(
            x=cone_x,
            y=cone_y,
            fill="toself",
            mode="lines",
            line=dict(color="rgba(76, 201, 240, 0.25)", width=1),
            fillcolor="rgba(76, 201, 240, 0.16)",
            name="AI uncertainty cone",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=observed["x_nm"],
            y=observed["y_nm"],
            mode="lines",
            line=dict(color="#f7f9fc", width=4),
            name="Observed ADS-B replay",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=future_actual["x_nm"],
            y=future_actual["y_nm"],
            mode="lines",
            line=dict(color="rgba(247, 249, 252, 0.35)", width=3, dash="dot"),
            name="Actual next 5 min",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ai_path["x_nm"],
            y=ai_path["y_nm"],
            mode="lines+markers",
            line=dict(color="#4cc9f0", width=4, dash="dash"),
            marker=dict(size=6),
            name="AI predictor",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=baseline_path["x_nm"],
            y=baseline_path["y_nm"],
            mode="lines",
            line=dict(color="#f77f00", width=3, dash="dash"),
            name="Basic predictor",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0],
            y=[0],
            mode="markers+text",
            marker=dict(size=14, color="#ff4b4b"),
            text=["DFW"],
            textposition="top center",
            name="KDFW",
        )
    )
    runway_lines = [
        ([-3.0, 3.0], [-0.7, 0.7]),
        ([-3.0, 3.0], [0.7, -0.7]),
    ]
    for idx, (x_values, y_values) in enumerate(runway_lines):
        fig.add_trace(
            go.Scatter(
                x=x_values,
                y=y_values,
                mode="lines",
                line=dict(color="rgba(255,255,255,0.45)", width=2),
                name="DFW runway hint" if idx == 0 else None,
                showlegend=idx == 0,
            )
        )

    if show_anomaly:
        anomaly = synthetic_route_drift(float(pred[0]), float(pred[1]), float(current["track_deg"]), q95_nm)
        fig.add_trace(
            go.Scatter(
                x=[float(anomaly["synthetic_x_nm"])],
                y=[float(anomaly["synthetic_y_nm"])],
                mode="markers+text",
                marker=dict(size=13, color="#ff4b4b", symbol="x"),
                text=["synthetic drift"],
                textposition="bottom center",
                name="Synthetic drift test",
            )
        )

    margin = max(35.0, float(flight["distance_to_dfw_nm"].max()) * 1.05)
    fig.update_layout(
        template="plotly_dark",
        height=610,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#07111f",
        margin=dict(l=10, r=10, t=42, b=10),
        title="DFW arrival replay: observed path, 5-minute AI forecast, and uncertainty",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(title="East/West from DFW (nautical miles)", range=[-margin, margin], gridcolor="#203047"),
        yaxis=dict(
            title="North/South from DFW (nautical miles)",
            range=[-margin, margin],
            gridcolor="#203047",
            scaleanchor="x",
            scaleratio=1,
        ),
    )
    return fig


def metric_value(metrics: pd.DataFrame, model: str, metric: str) -> float | None:
    rows = metrics[metrics["model"].eq(model) & metrics["metric"].eq(metric)]
    if rows.empty:
        return None
    return float(rows["value"].iloc[0])


st.markdown(
    """
    <style>
    .block-container { padding-top: 1.6rem; }
    div[data-testid="stMetric"] {
        background: #101827;
        border: 1px solid #263244;
        border-radius: 8px;
        padding: 0.8rem 0.9rem;
    }
    .radar-note {
        background: #0f1724;
        border-left: 4px solid #4cc9f0;
        border-radius: 6px;
        padding: 0.85rem 1rem;
        color: #dce7f5;
    }
    .small-muted { color: #aebed0; font-size: 0.94rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

flights, examples, metrics, uncertainty, feature_importance = load_data()
model_bundle = load_model()

if flights.empty or examples.empty or model_bundle is None:
    st.warning("Project artifacts are missing. Run `python scripts/run_pipeline.py` first.")
    st.stop()

model = model_bundle["model"]
model_name = str(model_bundle["name"])
q95_nm = float(model_bundle["q95_position_error_nm"])
source = str(flights["source"].mode().iloc[0])

st.sidebar.header("Replay Controls")
flight_ids = sorted(examples["flight_id"].unique())
selected_flight = st.sidebar.selectbox("DFW arrival flight", flight_ids)
selected_examples = examples[examples["flight_id"].eq(selected_flight)].sort_values("step").reset_index(drop=True)
selected_flight_rows = flights[flights["flight_id"].eq(selected_flight)].sort_values("step").reset_index(drop=True)

if selected_flight not in st.session_state:
    st.session_state[selected_flight] = int(selected_examples["step"].min())

min_step = int(selected_examples["step"].min())
max_step = int(selected_examples["step"].max())
step = st.sidebar.slider("Replay step", min_step, max_step, st.session_state[selected_flight], 1)
st.session_state[selected_flight] = step
show_anomaly = st.sidebar.checkbox("Show synthetic route-drift test", value=True)

row = selected_examples[selected_examples["step"].eq(step)].iloc[0]
current = selected_flight_rows[selected_flight_rows["step"].eq(step)].iloc[0]
pred = model.predict(pd.DataFrame([row[FEATURE_COLUMNS]], columns=FEATURE_COLUMNS))[0]
future_table = make_future_table(current, pred, row)
anomaly = synthetic_route_drift(float(pred[0]), float(pred[1]), float(current["track_deg"]), q95_nm)

hero_left, hero_right = st.columns([1.3, 0.9])
with hero_left:
    st.title("DFW Flight Trajectory Predictor")
    st.markdown(
        """
        <div class="radar-note">
        Pick a historical DFW arrival replay, scrub through the flight, and compare a basic motion predictor
        against an AI trajectory predictor looking five minutes into the future.
        </div>
        """,
        unsafe_allow_html=True,
    )
with hero_right:
    st.metric("Dataset", source.replace("_", " "))
    st.metric("Airport focus", "DFW arrivals", "commercial-style replay")

headline_cols = st.columns(4)
ai_error = metric_value(metrics, model_name, "mean_position_error_nm")
baseline_error = metric_value(metrics, "constant_motion_baseline", "mean_position_error_nm")
alt_error = metric_value(metrics, model_name, "mean_altitude_error_ft")
improvement = (
    100.0 * (float(baseline_error) - float(ai_error)) / float(baseline_error)
    if baseline_error and ai_error
    else None
)
headline_cols[0].metric("Best AI model", model_name.replace("_", " "))
headline_cols[1].metric("Avg 5-min error", f"{ai_error:.2f} nm" if ai_error is not None else "n/a")
headline_cols[2].metric("Altitude error", f"{alt_error:.0f} ft" if alt_error is not None else "n/a")
headline_cols[3].metric("Baseline improvement", f"{improvement:.1f}%" if improvement is not None else "n/a")

map_slot = st.empty()

if st.sidebar.button("Play replay preview"):
    for animated_step in range(min_step, max_step + 1, 2):
        animated_row = selected_examples[selected_examples["step"].eq(animated_step)].iloc[0]
        animated_current = selected_flight_rows[selected_flight_rows["step"].eq(animated_step)].iloc[0]
        animated_pred = model.predict(pd.DataFrame([animated_row[FEATURE_COLUMNS]], columns=FEATURE_COLUMNS))[0]
        map_slot.plotly_chart(
            build_map_figure(selected_flight_rows, animated_row, animated_pred, q95_nm, show_anomaly),
            width="stretch",
        )
        time.sleep(0.06)
else:
    map_slot.plotly_chart(build_map_figure(selected_flight_rows, row, pred, q95_nm, show_anomaly), width="stretch")

readout_cols = st.columns([0.95, 1.05])
with readout_cols[0]:
    st.subheader("Current Flight State")
    state_df = pd.DataFrame(
        [
            {
                "flight": selected_flight,
                "route": current["route_label"],
                "aircraft": current["aircraft_type"],
                "lat": f"{float(current['latitude']):.4f}",
                "lon": f"{float(current['longitude']):.4f}",
                "altitude_ft": f"{float(current['altitude_ft']):,.0f}",
                "speed_kt": f"{float(current['groundspeed_kt']):.0f}",
                "distance_to_dfw_nm": f"{float(current['distance_to_dfw_nm']):.1f}",
            }
        ]
    )
    st.dataframe(state_df, width="stretch", hide_index=True)

with readout_cols[1]:
    st.subheader("Five-Minute Future Table")
    display_future = future_table[["minutes_ahead", "latitude", "longitude", "altitude_ft", "groundspeed_kt"]].copy()
    display_future["minutes_ahead"] = display_future["minutes_ahead"].map(lambda v: f"{v:.0f}")
    display_future["latitude"] = display_future["latitude"].map(lambda v: f"{v:.4f}")
    display_future["longitude"] = display_future["longitude"].map(lambda v: f"{v:.4f}")
    display_future["altitude_ft"] = display_future["altitude_ft"].map(lambda v: f"{v:,.0f}")
    display_future["groundspeed_kt"] = display_future["groundspeed_kt"].map(lambda v: f"{v:.0f}")
    st.dataframe(display_future, width="stretch", hide_index=True)

st.subheader("Synthetic Route-Drift Test")
st.markdown(
    """
    <div class="radar-note">
    This is not claiming real safety certification. It is a synthetic test event: the app pushes the predicted endpoint
    sideways and scores how far it sits outside the model's normal 95% error band.
    </div>
    """,
    unsafe_allow_html=True,
)
anomaly_cols = st.columns(3)
anomaly_cols[0].metric("Synthetic drift", f"{float(anomaly['synthetic_drift_nm']):.1f} nm")
anomaly_cols[1].metric("Anomaly score", f"{float(anomaly['anomaly_score']):.2f}x")
anomaly_cols[2].metric("Label", str(anomaly["label"]))

st.subheader("Validation")
validation_cols = st.columns(2)
metric_chart = px.bar(
    metrics[metrics["metric"].isin(["mean_position_error_nm", "mean_altitude_error_ft", "mean_speed_error_kt"])],
    x="metric",
    y="value",
    color="model",
    barmode="group",
    title="Basic predictor vs AI predictor",
)
metric_chart.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#07111f")
validation_cols[0].plotly_chart(metric_chart, width="stretch")

if not feature_importance.empty:
    fi = feature_importance.sort_values("importance").tail(8)
    fi_fig = px.bar(
        fi,
        x="importance",
        y="feature",
        orientation="h",
        title="What the AI model leaned on",
        color="importance",
        color_continuous_scale=["#2a9d8f", "#4cc9f0"],
    )
    fi_fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#07111f", showlegend=False)
    validation_cols[1].plotly_chart(fi_fig, width="stretch")

with st.expander("Technical notes"):
    st.write(f"DFW reference point: `{DFW_LAT:.4f}, {DFW_LON:.4f}`")
    st.write(f"Prediction horizon: `{PREDICTION_HORIZON_MIN}` minutes")
    st.write("V1 runs from a synthetic DFW arrivals fallback dataset. The pipeline is shaped so OpenSky/traffic data can replace it later.")
    st.write("Simple label: basic predictor vs AI predictor.")
    st.write(f"Technical model: `{model_name}`")
