# ============================================================
# 1.1 Imports, Device Configuration & Artifact Loading
# ============================================================

import json
import math
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from matplotlib.patches import Arc, Rectangle
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, average_precision_score

device = torch.device("cpu")
MODEL_DIR = Path(__file__).resolve().parent / "models"
# Load model configuration
with open(MODEL_DIR / "model_config.json", "r", encoding="utf-8") as f:
    model_config = json.load(f)

FEATURE_COLUMNS: List[str] = list(model_config["feature_columns"])
NUMERICAL_FEATURES: List[str] = list(model_config["numerical_features"])
BINARY_FEATURES: List[str] = list(model_config["binary_features"])

# Load fitted StandardScaler
scaler = joblib.load(MODEL_DIR / "standard_scaler.joblib")
assert list(scaler.feature_names_in_) == NUMERICAL_FEATURES, (
    "StandardScaler feature names do not match model_config.json."
)


class OnTargetMLP(nn.Module):
    """Three-layer MLP matching the saved checkpoint architecture (37 -> 64 -> 32 -> 1)."""

    def __init__(self, input_size: int):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)


assert model_config["hidden_layers"] == [64, 32], (
    f"Unexpected hidden_layers in config: {model_config['hidden_layers']}"
)

mlp_model = OnTargetMLP(input_size=int(model_config["input_size"])).to(device)
try:
    state_dict = torch.load(MODEL_DIR / "ontarget_mlp.pth", map_location=device, weights_only=True)
except TypeError:
    state_dict = torch.load(MODEL_DIR / "ontarget_mlp.pth", map_location=device)
mlp_model.load_state_dict(state_dict)
mlp_model.eval()

# Optional logistic regression baseline
logistic_path = MODEL_DIR / "logistic_regression.joblib"
logistic_model = joblib.load(logistic_path) if logistic_path.is_file() else None

print("Model artifacts loaded successfully!")
print(f"  Device:             {device}")
print(f"  Input features:     {len(FEATURE_COLUMNS)} ({len(NUMERICAL_FEATURES)} numerical, {len(BINARY_FEATURES)} binary)")
print(f"  Best epoch:         {model_config.get('best_epoch', 'N/A')}")
print(f"  Logistic baseline:  {'Loaded' if logistic_model is not None else 'Not found (optional)'}")
# ============================================================
# 2.1 Spatial Geometry, Freeze-Frame Parsing & Input Adapter
# ============================================================

# Pitch constants (StatsBomb standard 120x80 yard coordinate system)
GOAL_X = 120.0
GOAL_Y_CENTER = 40.0
GOAL_Y_LEFT = 36.0
GOAL_Y_RIGHT = 44.0
GOAL_WIDTH = 8.0

ON_TARGET_OUTCOMES = {"Goal", "Saved", "Saved to Post"}

# Categorical defaults when a raw table omits a categorical column
CATEGORICAL_GROUPS: Dict[str, str] = {
    "body_part": "Right Foot",
    "technique": "Normal",
    "play_pattern": "Regular Play",
    "shot_type": "Open Play",
}

# Build canonical lookup tables from model_config.json
CATEGORY_OPTIONS: Dict[str, List[str]] = {
    prefix: [
        col[len(prefix) + 1:]
        for col in FEATURE_COLUMNS
        if col.startswith(f"{prefix}_")
    ]
    for prefix in CATEGORICAL_GROUPS
}

COLUMN_ALIASES: Dict[str, List[str]] = {
    "x": ["x", "shot_x", "location_x", "start_x", "pos_x", "x_coord"],
    "y": ["y", "shot_y", "location_y", "start_y", "pos_y", "y_coord"],
    "distance_to_goal": ["distance_to_goal", "distance", "dist_to_goal", "shot_distance"],
    "shot_angle_rad": ["shot_angle_rad", "angle_rad", "shot_angle"],
    "shot_angle_deg": ["shot_angle_deg", "angle_deg", "angle_degrees"],
    "defenders_in_cone": ["defenders_in_cone", "defenders", "num_defenders", "defenders_count"],
    "gk_in_cone": ["gk_in_cone", "goalkeeper_in_cone"],
    "closest_defender_dist": ["closest_defender_dist", "nearest_defender_dist", "defender_distance"],
    "gk_distance_to_goal": ["gk_distance_to_goal", "gk_dist", "goalkeeper_distance"],
    "under_pressure": ["under_pressure", "pressure"],
    "first_time": ["first_time", "first_touch"],
    "one_on_one": ["one_on_one", "one_v_one", "1v1"],
    "aerial_won": ["aerial_won", "aerial"],
    "open_goal": ["open_goal"],
    "body_part": ["body_part", "bodypart"],
    "technique": ["technique", "shot_technique"],
    "play_pattern": ["play_pattern", "playpattern"],
    "shot_type": ["shot_type", "shottype"],
    "is_goal": ["is_goal", "goal", "scored", "target", "label", "y_true", "actual_goal"],
}

BINARY_CONTEXT_COLS = [
    "under_pressure",
    "first_time",
    "one_on_one",
    "aerial_won",
    "open_goal",
    "gk_in_cone",
]

DEFAULT_NUMERIC_IMPUTATION = {
    "defenders_in_cone": 0.0,
    "closest_defender_dist": 30.0,
    "gk_distance_to_goal": 2.5,
}


def calculate_shot_geometry(x: float, y: float) -> Dict[str, float]:
    """Calculates Euclidean distance and visible goal angle (radians and degrees)."""
    dx = max(GOAL_X - x, 1e-5)
    dy = y - GOAL_Y_CENTER
    distance = math.hypot(dx, dy)

    angle_rad = math.atan2(
        GOAL_WIDTH * dx,
        dx**2 + dy**2 - (GOAL_WIDTH / 2.0) ** 2,
    )
    if angle_rad < 0:
        angle_rad += math.pi

    return {
        "distance_to_goal": round(distance, 4),
        "shot_angle_rad": round(angle_rad, 4),
        "shot_angle_deg": round(math.degrees(angle_rad), 4),
    }


def is_point_in_shooting_cone(px: float, py: float, sx: float, sy: float) -> bool:
    """Checks if (px, py) lies inside the triangle (sx, sy), (120, 36), (120, 44)."""
    ax, ay = sx, sy
    bx, by = GOAL_X, GOAL_Y_LEFT
    cx, cy = GOAL_X, GOAL_Y_RIGHT

    d1 = (px - bx) * (ay - by) - (ax - bx) * (py - by)
    d2 = (px - cx) * (by - cy) - (bx - cx) * (py - cy)
    d3 = (px - ax) * (cy - ay) - (cx - ax) * (py - ay)

    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)


def parse_freeze_frame(
    freeze_frame: Optional[List[Dict[str, Any]]], sx: float, sy: float
) -> Dict[str, Any]:
    """Extracts defensive pressure and goalkeeper positioning from StatsBomb freeze_frame."""
    if not freeze_frame:
        return {
            "has_freeze_frame": 0,
            "defenders_in_cone": np.nan,
            "gk_in_cone": np.nan,
            "closest_defender_dist": np.nan,
            "gk_distance_to_goal": np.nan,
        }

    defenders_in_cone = 0
    gk_in_cone = 0
    min_def_dist = float("inf")
    gk_dist_to_goal = np.nan

    for player in freeze_frame:
        if player.get("teammate", False):
            continue
        loc = player.get("location")
        if not loc or len(loc) < 2:
            continue

        px, py = float(loc[0]), float(loc[1])
        pos_field = player.get("position", {})
        pos_name = pos_field.get("name", "") if isinstance(pos_field, dict) else str(pos_field)
        is_gk = pos_name == "Goalkeeper"
        in_cone = is_point_in_shooting_cone(px, py, sx, sy)

        if is_gk:
            gk_in_cone = int(in_cone)
            gk_dist_to_goal = round(math.hypot(GOAL_X - px, GOAL_Y_CENTER - py), 4)
        else:
            if in_cone:
                defenders_in_cone += 1
            dist_to_shooter = math.hypot(px - sx, py - sy)
            if dist_to_shooter < min_def_dist:
                min_def_dist = dist_to_shooter

    return {
        "has_freeze_frame": 1,
        "defenders_in_cone": defenders_in_cone,
        "gk_in_cone": gk_in_cone,
        "closest_defender_dist": round(min_def_dist, 4) if min_def_dist != float("inf") else np.nan,
        "gk_distance_to_goal": gk_dist_to_goal,
    }


def _name_or_str(val: Any, default: str = "Unknown") -> str:
    if isinstance(val, dict):
        return str(val.get("name", default))
    return str(val) if val is not None else default


def extract_shots_from_statsbomb_data(
    data: Any,
    source_name: str = "json_input",
    exclude_penalties: bool = False,
) -> pd.DataFrame:
    """Parse StatsBomb event JSON (list of events, single event dict, or flat shot list)."""
    if isinstance(data, dict):
        if isinstance(data.get("events"), list):
            items = data["events"]
        elif "type" in data or "shot" in data:
            items = [data]
        else:
            return pd.DataFrame([data])
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError("Unsupported JSON structure: expected a list or dict.")

    if not items:
        return pd.DataFrame()

    # Check if items are raw StatsBomb events vs already-flattened shot records
    looks_like_events = any(
        isinstance(el, dict) and ("shot" in el or isinstance(el.get("type"), dict))
        for el in items
    )
    if not looks_like_events:
        return pd.DataFrame(items)

    records = []
    match_id_fallback = int(source_name) if str(source_name).isdigit() else source_name

    for ev in items:
        if not isinstance(ev, dict):
            continue
        ev_type = _name_or_str(ev.get("type"), "")
        if ev_type != "Shot":
            continue
        if ev.get("period", 1) == 5:
            continue

        shot = ev.get("shot", {}) or {}
        shot_type = _name_or_str(shot.get("type"), "Open Play")
        if shot_type.strip().lower() == "penalty":
            raise ValueError("Penalty shots are outside the model scope. Remove them before inference.")

        loc = ev.get("location")
        if not loc or len(loc) < 2:
            continue
        sx, sy = float(loc[0]), float(loc[1])

        outcome = _name_or_str(shot.get("outcome"), "Unknown")
        geo = calculate_shot_geometry(sx, sy)
        ff_metrics = parse_freeze_frame(shot.get("freeze_frame"), sx, sy)

        rec = {
            "shot_id": ev.get("id"),
            "match_id": ev.get("match_id", match_id_fallback),
            "period": ev.get("period"),
            "minute": ev.get("minute"),
            "second": ev.get("second"),
            "team_name": _name_or_str(ev.get("team"), None) if ev.get("team") else None,
            "player_name": _name_or_str(ev.get("player"), None) if ev.get("player") else None,
            "x": sx,
            "y": sy,
            **geo,
            "play_pattern": _name_or_str(ev.get("play_pattern"), "Regular Play"),
            "shot_type": shot_type,
            "body_part": _name_or_str(shot.get("body_part"), "Right Foot"),
            "technique": _name_or_str(shot.get("technique"), "Normal"),
            "under_pressure": int(bool(ev.get("under_pressure", False))),
            "first_time": int(bool(shot.get("first_time", False))),
            "one_on_one": int(bool(shot.get("one_on_one", False))),
            "aerial_won": int(bool(shot.get("aerial_won", False))),
            "open_goal": int(bool(shot.get("open_goal", False))),
            **ff_metrics,
        }
        if "statsbomb_xg" in shot and shot["statsbomb_xg"] is not None:
            rec["statsbomb_xg"] = float(shot["statsbomb_xg"])
        if outcome != "Unknown":
            rec["outcome_raw"] = outcome
            rec["is_on_target"] = int(outcome in ON_TARGET_OUTCOMES)
            rec["is_goal"] = int(outcome == "Goal")

        records.append(rec)

    return pd.DataFrame(records)


def load_raw_input(
    source: Union[str, Path, pd.DataFrame, Dict[str, Any], List[Dict[str, Any]]],
    exclude_penalties: bool = False,
) -> pd.DataFrame:
    """Load local CSV/JSON or an in-memory DataFrame, dict or list."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path)
        if path.suffix.lower() == ".json":
            return extract_shots_from_statsbomb_data(json.loads(path.read_text(encoding="utf-8-sig")), source_name=path.stem, exclude_penalties=exclude_penalties)
        raise ValueError("Use a CSV or JSON file.")
    if isinstance(source, pd.DataFrame):
        return source.copy()
    if isinstance(source, dict):
        return extract_shots_from_statsbomb_data(source, exclude_penalties=exclude_penalties)
    if isinstance(source, list):
        return extract_shots_from_statsbomb_data(source, exclude_penalties=exclude_penalties)

    raise ValueError(
        "Expected a CSV/JSON path, DataFrame, dict or list of records."
    )


def _coerce_binary_series(series: pd.Series) -> pd.Series:
    """Convert bools, numeric flags, or yes/no/true/false strings into 0/1 ints."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(float).ne(0).astype(int)

    truthy = {"1", "true", "t", "yes", "y"}
    falsy = {"0", "false", "f", "no", "n", "", "nan", "none"}

    def parse_val(v: Any) -> int:
        if pd.isna(v):
            return 0
        s = str(v).strip().lower()
        if s in truthy:
            return 1
        if s in falsy:
            return 0
        try:
            return int(float(s) != 0.0)
        except ValueError:
            return 0

    return series.map(parse_val)


def _match_canonical_category(val: Any, options: List[str], default_val: str) -> str:
    if pd.isna(val):
        return default_val
    raw = str(val).strip()
    norm = raw.lower().replace("_", " ").replace("-", " ")
    for opt in options:
        if norm == opt.lower():
            return opt
    return raw


def prepare_features_for_inference(
    raw_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Normalize, compute geometry, impute defaults, one-hot encode, and align
    any input DataFrame to the exact 37-feature schema in model_config.json.
    """
    if raw_df.empty:
        raise ValueError("Input dataset contains 0 shots.")

    df = raw_df.copy()
    notes: List[str] = []

    # Strip whitespace around column names and keep a lowercase lookup
    df.columns = [str(c).strip() for c in df.columns]
    lower_to_actual = {c.lower().replace(" ", "_"): c for c in df.columns}

    # Resolve common column aliases when canonical name is missing
    for canonical, aliases in COLUMN_ALIASES.items():
        if canonical in df.columns:
            continue
        for alias in aliases:
            if alias in lower_to_actual:
                actual = lower_to_actual[alias]
                df[canonical] = df[actual]
                if actual != canonical:
                    notes.append(f"Mapped column '{actual}' -> '{canonical}'")
                break

    # Support combined 'location' column like [108.0, 40.0] if x/y are missing
    if ("x" not in df.columns or "y" not in df.columns) and "location" in df.columns:
        parsed_locs = df["location"].map(
            lambda v: json.loads(v) if isinstance(v, str) and v.strip().startswith("[") else v
        )
        df["x"] = parsed_locs.map(lambda v: float(v[0]) if isinstance(v, (list, tuple)) and len(v) >= 2 else np.nan)
        df["y"] = parsed_locs.map(lambda v: float(v[1]) if isinstance(v, (list, tuple)) and len(v) >= 2 else np.nan)
        notes.append("Extracted 'x' and 'y' from 'location'")

    if "x" not in df.columns or "y" not in df.columns:
        raise ValueError(
            "Input data must include shot coordinates ('x' and 'y' on a 120x80 StatsBomb pitch)."
        )

    df["x"] = pd.to_numeric(df["x"], errors="coerce")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    if df["x"].isna().any() or df["y"].isna().any():
        bad_rows = int((df["x"].isna() | df["y"].isna()).sum())
        raise ValueError(f"Found {bad_rows} row(s) with missing or non-numeric 'x'/'y' coordinates.")

    if not (df["x"].between(0, 120).all() and df["y"].between(0, 80).all()):
        raise ValueError("Coordinates must be inside the StatsBomb pitch [0..120, 0..80].")

    # Reject penalties before categorical defaults can disguise unsupported inputs.
    if "shot_type" in df and df["shot_type"].astype(str).str.strip().str.lower().eq("penalty").any():
        raise ValueError("Penalty shots are outside the model scope.")
    for col in df.columns:
        if col.strip().lower() == "shot_type_penalty" and _coerce_binary_series(df[col]).any():
            raise ValueError("Penalty shots are outside the model scope.")

    # Compute missing distance_to_goal and shot_angle_rad
    if "shot_angle_rad" not in df.columns and "shot_angle_deg" in df.columns:
        df["shot_angle_rad"] = np.radians(pd.to_numeric(df["shot_angle_deg"], errors="coerce"))
        notes.append("Converted 'shot_angle_deg' -> 'shot_angle_rad'")

    if "distance_to_goal" in df.columns:
        df["distance_to_goal"] = pd.to_numeric(df["distance_to_goal"], errors="coerce")
    if "shot_angle_rad" in df.columns:
        df["shot_angle_rad"] = pd.to_numeric(df["shot_angle_rad"], errors="coerce")

    need_dist = "distance_to_goal" not in df.columns or df["distance_to_goal"].isna().any()
    need_angle = "shot_angle_rad" not in df.columns or df["shot_angle_rad"].isna().any()
    if need_dist or need_angle:
        geos = [calculate_shot_geometry(float(rx), float(ry)) for rx, ry in zip(df["x"], df["y"])]
        geo_df = pd.DataFrame(geos, index=df.index)
        if "distance_to_goal" not in df.columns:
            df["distance_to_goal"] = geo_df["distance_to_goal"]
            notes.append("Computed 'distance_to_goal' from (x, y)")
        elif df["distance_to_goal"].isna().any():
            df["distance_to_goal"] = df["distance_to_goal"].fillna(geo_df["distance_to_goal"])
            notes.append("Filled missing 'distance_to_goal' from (x, y)")

        if "shot_angle_rad" not in df.columns:
            df["shot_angle_rad"] = geo_df["shot_angle_rad"]
            notes.append("Computed 'shot_angle_rad' from (x, y)")
        elif df["shot_angle_rad"].isna().any():
            df["shot_angle_rad"] = df["shot_angle_rad"].fillna(geo_df["shot_angle_rad"])
            notes.append("Filled missing 'shot_angle_rad' from (x, y)")

    # Binary context flags
    defaulted_flags = []
    for col in BINARY_CONTEXT_COLS:
        if col not in df.columns:
            df[col] = 0
            defaulted_flags.append(col)
        else:
            if df[col].isna().any():
                notes.append(f"Filled missing '{col}' with 0")
            df[col] = _coerce_binary_series(df[col])
    if defaulted_flags:
        notes.append(f"Defaulted missing context flags to 0: {defaulted_flags}")

    # Numerical defensive/goalkeeper features
    for col, default_val in DEFAULT_NUMERIC_IMPUTATION.items():
        if col not in df.columns:
            df[col] = default_val
            notes.append(f"Defaulted missing '{col}' to {default_val}")
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            if df[col].isna().any():
                df[col] = df[col].fillna(default_val)
                notes.append(f"Imputed NaN '{col}' with {default_val}")

    # One-hot encode categorical attributes when raw columns are supplied
    for prefix, default_cat in CATEGORICAL_GROUPS.items():
        group_cols = [c for c in FEATURE_COLUMNS if c.startswith(f"{prefix}_")]
        has_existing_dummies = any(c in df.columns for c in group_cols)

        if prefix in df.columns and not has_existing_dummies:
            cleaned_cat = df[prefix].map(
                lambda v: _match_canonical_category(v, CATEGORY_OPTIONS[prefix], default_cat)
            )
            dummies = pd.get_dummies(cleaned_cat, prefix=prefix, dtype=int)
            for dcol in dummies.columns:
                df[dcol] = dummies[dcol]
        elif not has_existing_dummies:
            df[f"{prefix}_{default_cat}"] = 1
            notes.append(f"Defaulted missing '{prefix}' to '{default_cat}'")

        # Ensure every group column exists and rows without an active category get the default
        for gcol in group_cols:
            if gcol not in df.columns:
                df[gcol] = 0
            else:
                df[gcol] = _coerce_binary_series(df[gcol])

        row_sums = df[group_cols].sum(axis=1)
        if (row_sums == 0).any():
            df.loc[row_sums == 0, f"{prefix}_{default_cat}"] = 1
            notes.append(f"Assigned default '{prefix}={default_cat}' for row(s) with no active {prefix} category")

    # Penalties were rejected before encoding.

    # Reindex strictly to the 37 model features in training order
    X_aligned = df.reindex(columns=FEATURE_COLUMNS, fill_value=0).astype(np.float32)

    if not np.isfinite(X_aligned.to_numpy()).all():
        raise ValueError("Non-finite (NaN or Inf) values remain after preprocessing.")

    return X_aligned, df, notes
def predict_from_aligned_features(X_aligned: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Scale numerical features with the saved StandardScaler and run MLP (+ optional LogReg) inference."""
    X_scaled = X_aligned.copy()
    X_scaled[NUMERICAL_FEATURES] = scaler.transform(X_aligned[NUMERICAL_FEATURES]).astype(np.float32)
    X_scaled = X_scaled.astype(np.float32)

    X_tensor = torch.tensor(X_scaled.to_numpy(), dtype=torch.float32).to(device)
    mlp_model.eval()
    with torch.no_grad():
        logits = mlp_model(X_tensor)
        mlp_probs = torch.sigmoid(logits).cpu().numpy().reshape(-1)

    logreg_probs = None
    if logistic_model is not None:
        logreg_probs = logistic_model.predict_proba(X_scaled)[:, 1]

    return mlp_probs, logreg_probs


