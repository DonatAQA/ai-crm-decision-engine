import random
from pathlib import Path

import numpy as np
import pandas as pd


def generate_message(category: str, urgency: str, sentiment: str) -> str:
    messages = {
        "billing": [
            "I was charged twice and nobody is responding",
            "My invoice is incorrect and I need this fixed",
            "I want a refund for the extra charge",
            "Why was I billed again this month?",
        ],
        "technical": [
            "The app keeps crashing when I try to log in",
            "I cannot access my dashboard",
            "The system is very slow and keeps timing out",
            "My integration stopped working suddenly",
        ],
        "account": [
            "I cannot reset my password",
            "My account was locked and I need help",
            "I need to change my account email",
            "I cannot access my subscription settings",
        ],
        "general": [
            "I have a question about your product",
            "Can you explain how this feature works?",
            "Where can I find more information?",
            "I need help understanding my plan",
        ],
    }

    return random.choice(messages[category])


def calculate_escalation_probability(
    user_tier: str,
    history_tickets: int,
    tenure_months: int,
    monthly_spend: float,
    category: str,
    urgency: str,
    sentiment: str,
) -> float:
    probability = 0.02

    if urgency == "high":
        probability += 0.20
    elif urgency == "medium":
        probability += 0.12

    if sentiment == "negative":
        probability += 0.18
    elif sentiment == "neutral":
        probability += 0.08

    if category == "billing":
        probability += 0.10
    elif category == "technical":
        probability += 0.10

    if user_tier == "premium":
        probability += 0.12
    elif user_tier == "standard":
        probability += 0.06

    if history_tickets >= 5:
        probability += 0.12
    elif history_tickets >= 3:
        probability += 0.06

    if tenure_months <= 3:
        probability += 0.08

    if monthly_spend >= 100:
        probability += 0.10

    probability = probability * 0.3

    return min(probability, 0.9)


def build_dataset(n_rows: int = 2000) -> pd.DataFrame:
    rows = []

    user_tiers = ["free", "standard", "premium"]
    categories = ["billing", "technical", "account", "general"]
    urgencies = ["low", "medium", "high"]
    sentiments = ["positive", "neutral", "negative"]

    for _ in range(n_rows):
        user_tier = random.choices(
            user_tiers,
            weights=[0.45, 0.35, 0.20],
        )[0]

        category = random.choices(
            categories,
            weights=[0.30, 0.30, 0.20, 0.20],
        )[0]

        urgency = random.choices(
            urgencies,
            weights=[0.45, 0.35, 0.20],
        )[0]

        sentiment = random.choices(
            sentiments,
            weights=[0.20, 0.45, 0.35],
        )[0]

        history_tickets = np.random.poisson(lam=2)
        tenure_months = random.randint(1, 48)

        if user_tier == "premium":
            monthly_spend = round(random.uniform(80, 250), 2)
        elif user_tier == "standard":
            monthly_spend = round(random.uniform(25, 120), 2)
        else:
            monthly_spend = round(random.uniform(0, 40), 2)

        message = generate_message(
            category=category,
            urgency=urgency,
            sentiment=sentiment,
        )

        escalation_probability = calculate_escalation_probability(
            user_tier=user_tier,
            history_tickets=history_tickets,
            tenure_months=tenure_months,
            monthly_spend=monthly_spend,
            category=category,
            urgency=urgency,
            sentiment=sentiment,
        )

        escalated = int(np.random.rand() < escalation_probability)

        rows.append(
            {
                "message": message,
                "user_tier": user_tier,
                "history_tickets": history_tickets,
                "tenure_months": tenure_months,
                "monthly_spend": monthly_spend,
                "category": category,
                "urgency": urgency,
                "sentiment": sentiment,
                "escalated": escalated,
            }
        )

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = build_dataset(n_rows=2000)

    project_root = Path(__file__).resolve().parents[2]
    output_path = project_root / "data" / "processed" / "crm_decision_dataset.csv"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print("Dataset created successfully")
    print(f"Path: {output_path}")
    print(f"Rows: {len(df)}")

    print("\nSample:")
    print(df.head())

    print("\nEscalation distribution:")
    print(df["escalated"].value_counts())

    print("\nEscalation ratio:")
    print(df["escalated"].value_counts(normalize=True))

    print("\nPositive class ratio:")
    print(df["escalated"].mean())