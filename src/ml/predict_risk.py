import random
from pathlib import Path

import joblib
import pandas as pd

from src.ml.features import add_features


def load_models():
    project_root = Path(__file__).resolve().parents[2]

    logreg_path = project_root / "artifacts" / "logreg_model.joblib"
    xgb_path = project_root / "artifacts" / "xgb_model.joblib"

    logreg_model = joblib.load(logreg_path)
    xgb_model = joblib.load(xgb_path)

    return logreg_model, xgb_model


# --- Load once (important for performance) ---
LOGREG_MODEL, XGB_MODEL = load_models()


def choose_model():
    # 70% Logistic Regression, 30% XGBoost
    if random.random() < 0.7:
        return "logreg", LOGREG_MODEL
    return "xgb", XGB_MODEL


def predict_risk(input_data: dict) -> tuple:
    model_name, model = choose_model()

    df = pd.DataFrame([input_data])

    df = add_features(df)
    df = df.drop(columns=["message"])

    risk_score = model.predict_proba(df)[0][1]

    return round(float(risk_score), 4), model_name


if __name__ == "__main__":
    sample_input = {
        "message": "I was charged twice and nobody is responding",
        "user_tier": "premium",
        "history_tickets": 4,
        "tenure_months": 18,
        "monthly_spend": 120,
        "category": "billing",
        "urgency": "high",
        "sentiment": "negative",
    }

    score, model_used = predict_risk(sample_input)

    print("Risk score:", score)
    print("Model used:", model_used)