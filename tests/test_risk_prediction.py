from src.ml.predict_risk import predict_risk


def test_predict_risk_returns_valid_score_and_model_name():
    input_data = {
        "message": "The app keeps crashing when I try to log in",
        "user_tier": "standard",
        "history_tickets": 2,
        "tenure_months": 12,
        "monthly_spend": 60.0,
        "category": "technical",
        "urgency": "medium",
        "sentiment": "negative",
    }

    risk_score, model_used = predict_risk(input_data)

    assert 0.0 <= risk_score <= 1.0
    assert model_used in ["logreg", "xgb"]