from src.decision.decision_engine import make_decision


def test_high_risk_premium_billing_ticket_is_urgent():
    result = make_decision(
        category="billing",
        urgency="high",
        sentiment="negative",
        risk_score=0.8,
        user_tier="premium",
    )

    assert result["priority"] == "urgent"
    assert result["route_to"] == "billing_team"
    assert result["escalate"] is True


def test_low_risk_general_ticket_is_low_priority():
    result = make_decision(
        category="other",
        urgency="low",
        sentiment="neutral",
        risk_score=0.1,
        user_tier="free",
    )

    assert result["priority"] == "low"
    assert result["route_to"] == "general_support_team"
    assert result["escalate"] is False