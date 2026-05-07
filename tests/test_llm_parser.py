from src.llm.parser import parse_llm_response


def test_parse_valid_llm_json():
    response = '{"category": "billing", "urgency": "high", "sentiment": "negative"}'

    result = parse_llm_response(response)

    assert result["category"] == "billing"
    assert result["urgency"] == "high"
    assert result["sentiment"] == "negative"


def test_parse_invalid_llm_json_returns_fallback():
    response = "Sure, this looks like a billing issue."

    result = parse_llm_response(response)

    assert result["category"] == "other"
    assert result["urgency"] == "low"
    assert result["sentiment"] == "neutral"


def test_missing_fields_return_defaults():
    response = '{"category": "technical"}'

    result = parse_llm_response(response)

    assert result["category"] == "technical"
    assert result["urgency"] == "low"
    assert result["sentiment"] == "neutral"