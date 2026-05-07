import json


DEFAULT_LLM_OUTPUT = {
    "category": "other",
    "urgency": "low",
    "sentiment": "neutral",
}


def parse_llm_response(response_text: str) -> dict:
    try:
        parsed = json.loads(response_text)

        category = parsed.get("category", "other")
        urgency = parsed.get("urgency", "low")
        sentiment = parsed.get("sentiment", "neutral")

        return {
            "category": category,
            "urgency": urgency,
            "sentiment": sentiment,
        }

    except json.JSONDecodeError:
        return DEFAULT_LLM_OUTPUT