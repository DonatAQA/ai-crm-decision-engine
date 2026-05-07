import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- Basic derived features ---
    df["tickets_per_month"] = df["history_tickets"] / (df["tenure_months"] + 1)

    # --- Binary flags ---
    df["is_premium"] = (df["user_tier"] == "premium").astype(int)
    df["is_high_spend"] = (df["monthly_spend"] >= 100).astype(int)

    # --- LLM-based interaction features ---
    df["negative_high_urgency"] = (
        (df["sentiment"] == "negative") & (df["urgency"] == "high")
    ).astype(int)

    df["billing_high_risk"] = (
        (df["category"] == "billing") & (df["urgency"] == "high")
    ).astype(int)

    df["technical_issue"] = (df["category"] == "technical").astype(int)

    return df


def get_feature_columns():
    numerical_features = [
        "history_tickets",
        "tenure_months",
        "monthly_spend",
        "tickets_per_month",
    ]

    categorical_features = [
        "user_tier",
        "category",
        "urgency",
        "sentiment",
    ]

    binary_features = [
        "is_premium",
        "is_high_spend",
        "negative_high_urgency",
        "billing_high_risk",
        "technical_issue",
    ]

    return numerical_features, categorical_features, binary_features