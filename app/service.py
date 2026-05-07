from time import time

from src.ml.predict_risk import predict_risk
from src.decision.decision_engine import make_decision
from src.llm.llm_client import analyze_message
from src.monitoring.logger import logger
from src.monitoring.metrics import increment, record_latency


def process_ticket(input_data: dict) -> dict:
    start_time = time()
    increment("request_count")

    try:
        logger.info("Processing new ticket")

        # --- Step 1: LLM ---
        llm_result = analyze_message(input_data["message"])
        logger.info(f"LLM output: {llm_result}")

        enriched_input = {
            **input_data,
            **llm_result,
        }

        # --- Step 2: ML (A/B testing) ---
        risk_score, model_used = predict_risk(enriched_input)
        logger.info(f"Risk score: {risk_score} | Model: {model_used}")

        # --- Step 3: Decision ---
        decision = make_decision(
            category=enriched_input["category"],
            urgency=enriched_input["urgency"],
            sentiment=enriched_input["sentiment"],
            risk_score=risk_score,
            user_tier=enriched_input["user_tier"],
        )

        result = {
            "category": enriched_input["category"],
            "urgency": enriched_input["urgency"],
            "sentiment": enriched_input["sentiment"],
            "risk_score": risk_score,
            "model_used": model_used,
            "priority": decision["priority"],
            "route_to": decision["route_to"],
            "escalate": decision["escalate"],
            "reason": decision["reason"],
        }

        increment(f"{model_used}_requests")
        increment("success_count")

        latency = record_latency(start_time)
        logger.info(f"Decision created successfully in {latency}s")

        return result

    except Exception as e:
        increment("error_count")
        latency = record_latency(start_time)

        logger.error(f"Error processing ticket: {e} (latency={latency}s)")

        return {
            "category": "other",
            "urgency": "low",
            "sentiment": "neutral",
            "risk_score": 0.0,
            "model_used": "fallback",
            "priority": "low",
            "route_to": "general_support_team",
            "escalate": False,
            "reason": "Fallback response due to system error",
        }


if __name__ == "__main__":
    sample_input = {
        "message": "I was charged twice and nobody is responding",
        "user_tier": "premium",
        "history_tickets": 4,
        "tenure_months": 18,
        "monthly_spend": 120,
    }

    result = process_ticket(sample_input)

    print(result)