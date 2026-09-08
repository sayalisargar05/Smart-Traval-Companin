"""
crowd_model.py
-----------------------------------------------------------------
Everything about the crowd-level model lives in this one file:
  1. PREPROCESSING - loads Data/crowd_data.csv (100 rows) + encoding
  2. TRAINING       - trains and saves the RandomForestClassifier
  3. PREDICTION     - loads the saved model and predicts

main.py only imports LOCATIONS, DAYS, is_airport, and
predict_crowd_level from here — it never touches sklearn/pandas
directly, so no changes are needed in main.py.

To (re)train manually:
    python crowd_model.py
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "crowd_model.pkl"
DATA_PATH = BASE_DIR / "Data" / "crowd_data.csv"

LOCATIONS = ["Vanaz", "Garware College", "Deccan Gymkhana", "PMC", "Civil Court",
             "Gate 1", "Gate 2", "Gate 3", "Gate 4"]
AIRPORT_GATES = {"Gate 1", "Gate 2", "Gate 3", "Gate 4"}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

_bundle = None  # cached in memory after first load


def is_airport(location: str) -> bool:
    return location in AIRPORT_GATES


# ==========================================================================
# 1. PREPROCESSING
# ==========================================================================

def load_raw_data() -> pd.DataFrame:
    """Loads the 100-row historical crowd dataset from Data/crowd_data.csv.
    Columns: location, day, hour, level (low/medium/high).
    Replace this CSV with real footfall data later — everything
    downstream (encoding, training, prediction) stays the same."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Make sure Data/crowd_data.csv exists."
        )
    df = pd.read_csv(DATA_PATH)

    required_cols = {"location", "day", "hour", "level"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"crowd_data.csv is missing columns: {missing}")

    return df


def fit_encoders(df: pd.DataFrame):
    """Fits LabelEncoders for location and day on the training data."""
    loc_encoder = LabelEncoder().fit(df["location"])
    day_encoder = LabelEncoder().fit(df["day"])
    return loc_encoder, day_encoder


def encode_features(df: pd.DataFrame, loc_encoder: LabelEncoder, day_encoder: LabelEncoder) -> pd.DataFrame:
    """Turns location/day/hour columns into a numeric feature matrix.
    Used both for the full training set and for a single prediction row."""
    return pd.DataFrame({
        "location": loc_encoder.transform(df["location"]),
        "day": day_encoder.transform(df["day"]),
        "hour": df["hour"],
    })


# ==========================================================================
# 2. TRAINING
# ==========================================================================

def train() -> dict:
    """Loads the 100-row dataset, trains the classifier, saves it to disk."""
    df = load_raw_data()

    loc_encoder, day_encoder = fit_encoders(df)
    X = encode_features(df, loc_encoder, day_encoder)
    y = df["level"]

    # n_estimators/max_depth kept modest since the training set is small (100 rows)
    model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    model.fit(X, y)

    bundle = {
        "model": model,
        "loc_encoder": loc_encoder,
        "day_encoder": day_encoder,
    }
    joblib.dump(bundle, MODEL_PATH)
    return bundle


def get_crowd_model() -> dict:
    """Returns the trained model bundle, training it first if needed.
    Cached in memory after the first call."""
    global _bundle
    if _bundle is not None:
        return _bundle

    if MODEL_PATH.exists():
        _bundle = joblib.load(MODEL_PATH)
    else:
        _bundle = train()

    return _bundle


# ==========================================================================
# 3. PREDICTION
# ==========================================================================

def predict_crowd_level(location: str, day: str, hour: int) -> dict:
    """Predicts crowd level for one location/day/hour.
    Returns: {"level": "low"|"medium"|"high", "crowd_score": float}
    """
    if location not in LOCATIONS:
        raise ValueError(f"Unknown location: '{location}'. Known values: {LOCATIONS}")
    if day not in DAYS:
        raise ValueError(f"Unknown day: '{day}'. Known values: {DAYS}")

    bundle = get_crowd_model()
    model = bundle["model"]
    loc_encoder = bundle["loc_encoder"]
    day_encoder = bundle["day_encoder"]

    row = pd.DataFrame([{"location": location, "day": day, "hour": hour}])
    X = encode_features(row, loc_encoder, day_encoder)

    level = model.predict(X)[0]
    proba = dict(zip(model.classes_, model.predict_proba(X)[0]))
    score = round(float(proba.get(level, 0)), 2)

    return {"level": level, "crowd_score": score}


if __name__ == "__main__":
    train()
    print(f"Trained on {len(load_raw_data())} rows -> saved model to {MODEL_PATH}")