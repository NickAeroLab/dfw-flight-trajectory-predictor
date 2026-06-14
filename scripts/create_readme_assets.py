from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from dfw_trajectory.config import (
    ARTIFACTS_DIR,
    DOCS_ASSETS_DIR,
    FEATURE_COLUMNS,
    HORIZON_STEPS,
    MODELS_DIR,
    PROCESSED_DIR,
)
from dfw_trajectory.features import interpolate_path


BG = "#07111f"
PANEL = "#101827"
SIDEBAR = "#171b26"
BORDER = "#263244"
TEXT = "#f7f9fc"
MUTED = "#aebed0"
CYAN = "#4cc9f0"
ORANGE = "#f77f00"
RED = "#ff4b4b"
GREEN = "#2a9d8f"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def card(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], fill: str = PANEL) -> None:
    draw.rounded_rectangle(box, radius=12, fill=fill, outline=BORDER, width=1)


def text_fit(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, max_width: int, size: int, fill: str, bold: bool = False) -> None:
    while draw.textlength(text, font=font(size, bold=bold)) > max_width and size > 12:
        size -= 1
    draw.text(xy, text, fill=fill, font=font(size, bold=bold))


def metric_card(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], label: str, value: str, detail: str = "") -> None:
    card(draw, box)
    x1, y1, x2, _ = box
    draw.text((x1 + 16, y1 + 14), label, fill=MUTED, font=font(16))
    text_fit(draw, (x1 + 16, y1 + 39), value, x2 - x1 - 32, 27, TEXT, bold=True)
    if detail:
        draw.text((x1 + 16, y1 + 75), detail, fill=CYAN, font=font(14))


def map_to_pixels(x_nm: float, y_nm: float, box: tuple[int, int, int, int], limit: float) -> tuple[int, int]:
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    scale = min((x2 - x1), (y2 - y1)) / (2 * limit)
    return int(cx + x_nm * scale), int(cy - y_nm * scale)


def draw_radar_map(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    flight: pd.DataFrame,
    row: pd.Series,
    pred: np.ndarray,
    q95_nm: float,
) -> None:
    card(draw, box, fill="#081421")
    x1, y1, x2, y2 = box
    draw.text((x1 + 18, y1 + 16), "DFW arrival replay", fill=TEXT, font=font(22, bold=True))
    draw.text((x1 + 18, y1 + 45), "Observed path + 5-minute AI forecast", fill=MUTED, font=font(15))

    plot_box = (x1 + 35, y1 + 78, x2 - 35, y2 - 30)
    limit = max(45.0, float(flight["distance_to_dfw_nm"].max()) * 1.05)
    cx, cy = map_to_pixels(0, 0, plot_box, limit)
    for radius in [20, 40, 60, 80, 100, 120]:
        r_px = int(radius / limit * min(plot_box[2] - plot_box[0], plot_box[3] - plot_box[1]) / 2)
        draw.ellipse((cx - r_px, cy - r_px, cx + r_px, cy + r_px), outline="#1e314a", width=1)
    draw.line((plot_box[0], cy, plot_box[2], cy), fill="#1e314a", width=1)
    draw.line((cx, plot_box[1], cx, plot_box[3]), fill="#1e314a", width=1)

    current_step = int(row["step"])
    future_step = int(row["future_step"])
    observed = flight[flight["step"].le(current_step)]
    actual_future = flight[(flight["step"].ge(current_step)) & (flight["step"].le(future_step))]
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
        float(row["baseline_x_nm"]),
        float(row["baseline_y_nm"]),
        float(row["baseline_altitude_ft"]),
    )

    def points(df: pd.DataFrame) -> list[tuple[int, int]]:
        return [map_to_pixels(float(r["x_nm"]), float(r["y_nm"]), plot_box, limit) for _, r in df.iterrows()]

    if len(observed) > 1:
        draw.line(points(observed), fill=TEXT, width=4)
    if len(actual_future) > 1:
        draw.line(points(actual_future), fill="#62758a", width=3)
    draw.line(points(ai_path), fill=CYAN, width=4)
    draw.line(points(baseline_path), fill=ORANGE, width=3)
    end_px = map_to_pixels(float(pred[0]), float(pred[1]), plot_box, limit)
    q_px = int(q95_nm / limit * min(plot_box[2] - plot_box[0], plot_box[3] - plot_box[1]) / 2)
    draw.ellipse((end_px[0] - q_px, end_px[1] - q_px, end_px[0] + q_px, end_px[1] + q_px), outline=CYAN, width=2)
    draw.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), fill=RED)
    draw.text((cx + 10, cy - 18), "DFW", fill=TEXT, font=font(14, bold=True))


def draw_slider(draw: ImageDraw.ImageDraw, y: int, label: str, value: str) -> None:
    draw.text((24, y), label, fill=TEXT, font=font(16, bold=True))
    draw.line((24, y + 34, 210, y + 34), fill="#394253", width=5)
    draw.line((24, y + 34, 156, y + 34), fill=RED, width=5)
    draw.ellipse((149, y + 27, 163, y + 41), fill=RED)
    draw.text((155, y + 12), value, fill=RED, font=font(14, bold=True))


def render_frame(
    flights: pd.DataFrame,
    examples: pd.DataFrame,
    metrics: pd.DataFrame,
    feature_importance: pd.DataFrame,
    model_bundle: dict[str, object],
    step_index: int,
) -> Image.Image:
    image = Image.new("RGB", (1280, 760), BG)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 240, 760), fill=SIDEBAR)
    draw.text((24, 30), "Replay Controls", fill=TEXT, font=font(24, bold=True))

    flight_id = str(examples["flight_id"].iloc[0])
    row = examples.iloc[min(step_index, len(examples) - 1)]
    flight = flights[flights["flight_id"].eq(flight_id)].sort_values("step").reset_index(drop=True)
    current = flight[flight["step"].eq(int(row["step"]))].iloc[0]
    pred = model_bundle["model"].predict(pd.DataFrame([row[FEATURE_COLUMNS]], columns=FEATURE_COLUMNS))[0]

    draw_slider(draw, 90, "DFW arrival", flight_id)
    draw_slider(draw, 168, "Replay step", str(int(row["step"])))
    draw_slider(draw, 246, "Horizon", "5 min")
    draw_slider(draw, 324, "Anomaly demo", "on")

    draw.text((275, 38), "DFW Flight Trajectory Predictor", fill=TEXT, font=font(40, bold=True))
    draw.text((277, 93), "Dark radar-style ADS-B replay with a 5-minute AI trajectory forecast.", fill=MUTED, font=font(20))

    model_name = str(model_bundle["name"])
    ai_error = float(metrics[(metrics["model"] == model_name) & (metrics["metric"] == "mean_position_error_nm")]["value"].iloc[0])
    baseline_error = float(metrics[(metrics["model"] == "constant_motion_baseline") & (metrics["metric"] == "mean_position_error_nm")]["value"].iloc[0])
    improvement = 100 * (baseline_error - ai_error) / baseline_error
    metric_card(draw, (275, 145, 500, 240), "Best AI model", model_name.replace("_", " "), "technical details below")
    metric_card(draw, (520, 145, 745, 240), "Avg 5-min error", f"{ai_error:.2f} nm", "held-out flights")
    metric_card(draw, (765, 145, 990, 240), "Baseline improvement", f"{improvement:.1f}%", "vs basic predictor")

    metric_card(draw, (1010, 145, 1238, 240), "Current altitude", f"{float(current['altitude_ft']):,.0f} ft", f"{float(current['groundspeed_kt']):.0f} kt")
    draw_radar_map(draw, (275, 270, 865, 730), flight, row, pred, float(model_bundle["q95_position_error_nm"]))

    card(draw, (890, 270, 1238, 486))
    draw.text((908, 292), "Five-minute future", fill=TEXT, font=font(22, bold=True))
    future_lines = [
        ("AI endpoint east/west", f"{float(pred[0]):.1f} nm"),
        ("AI endpoint north/south", f"{float(pred[1]):.1f} nm"),
        ("Predicted altitude", f"{float(pred[2]):,.0f} ft"),
        ("Predicted speed", f"{float(pred[3]):.0f} kt"),
    ]
    y = 335
    for label, value in future_lines:
        draw.text((908, y), label, fill=MUTED, font=font(16))
        draw.text((1145, y), value, fill=TEXT, font=font(16, bold=True))
        y += 38

    card(draw, (890, 510, 1238, 730))
    draw.text((908, 532), "What the model learned", fill=TEXT, font=font(22, bold=True))
    top_features = feature_importance.head(4)
    y = 575
    for _, feature in top_features.iterrows():
        label = str(feature["feature"])
        value = float(feature["importance"])
        draw.text((908, y), label, fill=MUTED, font=font(15))
        draw.rounded_rectangle((1055, y + 3, 1195, y + 18), radius=7, fill="#263244")
        draw.rounded_rectangle((1055, y + 3, 1055 + int(140 * value / max(float(top_features["importance"].max()), 0.01)), y + 18), radius=7, fill=GREEN)
        draw.text((1205, y), f"{value:.2f}", fill=TEXT, font=font(14, bold=True))
        y += 38

    return image


def main() -> None:
    DOCS_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    flights = pd.read_csv(PROCESSED_DIR / "dfw_arrivals_replay.csv")
    examples_all = pd.read_csv(PROCESSED_DIR / "trajectory_examples.csv")
    metrics = pd.read_csv(ARTIFACTS_DIR / "metrics.csv")
    feature_importance = pd.read_csv(ARTIFACTS_DIR / "feature_importance.csv")
    model_bundle = joblib.load(MODELS_DIR / "best_model.joblib")

    flight_id = sorted(examples_all["flight_id"].unique())[0]
    examples = examples_all[examples_all["flight_id"].eq(flight_id)].sort_values("step").reset_index(drop=True)

    preview = render_frame(flights, examples, metrics, feature_importance, model_bundle, step_index=len(examples) // 2)
    preview.save(DOCS_ASSETS_DIR / "app-screenshot.png", optimize=True)

    frames = []
    frame_positions = np.linspace(0, len(examples) - 1, 30, dtype=int)
    for step_index in frame_positions:
        frame = render_frame(flights, examples, metrics, feature_importance, model_bundle, int(step_index))
        frames.append(frame.resize((960, 570), Image.Resampling.LANCZOS))
    frames[0].save(
        DOCS_ASSETS_DIR / "demo.gif",
        save_all=True,
        append_images=frames[1:],
        duration=1000,
        loop=0,
        optimize=True,
    )
    print(f"Wrote {DOCS_ASSETS_DIR / 'app-screenshot.png'}")
    print(f"Wrote {DOCS_ASSETS_DIR / 'demo.gif'}")


if __name__ == "__main__":
    main()
