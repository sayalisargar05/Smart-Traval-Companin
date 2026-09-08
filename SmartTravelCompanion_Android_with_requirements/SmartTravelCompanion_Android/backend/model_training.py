"""
model_training.py
==================
Trains the flight-status classifier and exposes get_model(), which is
what main.py imports and calls.
"""

import os
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

DATA_PATH = os.path.join(os.path.dirname(__file__), "Data", "flight_status_dataset.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "flight_model.pkl")

FEATURE_COLS = ["airline", "source", "destination", "weather"]
TARGET_COL = "status"

RAW_COLUMN_MAP = {
    "airline": "Airline",
    "source": "Source",
    "destination": "Destination",
    "weather": "Weather",
    "status": "Status",
}


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"flight_status_dataset.csv not found at {path}.")
    df = pd.read_csv(path)
    df = df.rename(columns={v: k for k, v in RAW_COLUMN_MAP.items()})
    return df


def train_and_save(data_path: str = DATA_PATH, model_path: str = MODEL_PATH) -> dict:
    df = load_data(data_path)

    encoders = {}
    encoded_df = pd.DataFrame()

    for col in FEATURE_COLS + [TARGET_COL]:
        le = LabelEncoder()
        encoded_df[col] = le.fit_transform(df[col])
        encoders[col] = le

    X = encoded_df[FEATURE_COLS]
    y = encoded_df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print(f"Test accuracy: {accuracy_score(y_test, preds):.2f}")
    print(classification_report(y_test, preds, zero_division=0))

    bundle = {
        "model": model,
        "encoders": encoders,
        "feature_columns": FEATURE_COLS,
        "target_column": TARGET_COL,
    }

    joblib.dump(bundle, model_path)
    print(f"Model saved to {model_path}")
    return bundle


def get_model(model_path: str = MODEL_PATH) -> dict:
    if not os.path.exists(model_path):
        return train_and_save(model_path=model_path)

    bundle = joblib.load(model_path)

    if not isinstance(bundle, dict) or "encoders" not in bundle:
        print(f"{model_path} is in an old/incompatible format — retraining.")
        return train_and_save(model_path=model_path)

    return bundle


def predict_flight_status(airline: str, source: str, destination: str, weather: str) -> dict:
    bundle = get_model()
    model = bundle["model"]
    encoders = bundle["encoders"]

    raw = {"airline": airline, "source": source, "destination": destination, "weather": weather}
    encoded = [encoders[col].transform([raw[col]])[0] for col in bundle["feature_columns"]]

    pred_index = model.predict([encoded])[0]
    proba = model.predict_proba([encoded])[0]

    target_encoder = encoders[bundle["target_column"]]
    predicted_status = target_encoder.inverse_transform([pred_index])[0]
    probabilities = {
        cls: round(float(p), 3)
        for cls, p in zip(target_encoder.inverse_transform(range(len(proba))), proba)
    }

    return {"status": predicted_status, "probabilities": probabilities}


if __name__ == "__main__":
    train_and_save()

    examples = [
        ("IndiGo", "Pune", "Mumbai", "Clear"),
        ("Vistara", "Delhi", "Bengaluru", "Cloudy"),
        ("SpiceJet", "Hyderabad", "Pune", "Fog"),
        ("Air India", "Mumbai", "Delhi", "Storm"),
        ("Akasa Air", "Bengaluru", "Pune", "Rain"),
    ]

    print("\nSample predictions:")
    for airline, source, destination, weather in examples:
        result = predict_flight_status(airline, source, destination, weather)
        print(
            f"{airline} | {source} -> {destination} | {weather} "
            f"=> {result['status']}  {result['probabilities']}"
        )