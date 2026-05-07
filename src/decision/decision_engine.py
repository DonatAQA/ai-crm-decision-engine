def get_route(category: str) -> str:
    if category == "billing":
        return "billing_team"

    if category == "technical":
        return "technical_support_team"

    if category == "account":
        return "account_support_team"

    return "general_support_team"


def get_priority(
    urgency: str,
    sentiment: str,
    risk_score: float,
    user_tier: str,
) -> str:
    if urgency == "high" and risk_score >= 0.7:
        return "urgent"

    if risk_score >= 0.7:
        return "urgent"

    if urgency == "high":
        return "high"

    if user_tier == "premium" and sentiment == "negative":
        return "high"

    if risk_score >= 0.5:
        return "high"

    if risk_score >= 0.3:
        return "medium"

    return "low"


def should_escalate(
    priority: str,
    risk_score: float,
    user_tier: str,
    sentiment: str,
) -> bool:
    if priority == "urgent":
        return True

    if risk_score >= 0.7:
        return True

    if user_tier == "premium" and sentiment == "negative":
        return True

    return False


def build_reason(
    category: str,
    urgency: str,
    sentiment: str,
    risk_score: float,
    user_tier: str,
    priority: str,
    route_to: str,
    escalate: bool,
) -> str:
    return (
        f"{priority.capitalize()} priority assigned because the ticket is categorized as "
        f"{category}, urgency is {urgency}, sentiment is {sentiment}, "
        f"user tier is {user_tier}, and predicted escalation risk is {risk_score}. "
        f"Routed to {route_to}. Escalation required: {escalate}."
    )


def make_decision(
    category: str,
    urgency: str,
    sentiment: str,
    risk_score: float,
    user_tier: str,
) -> dict:
    route_to = get_route(category)

    priority = get_priority(
        urgency=urgency,
        sentiment=sentiment,
        risk_score=risk_score,
        user_tier=user_tier,
    )

    escalate = should_escalate(
        priority=priority,
        risk_score=risk_score,
        user_tier=user_tier,
        sentiment=sentiment,
    )

    reason = build_reason(
        category=category,
        urgency=urgency,
        sentiment=sentiment,
        risk_score=risk_score,
        user_tier=user_tier,
        priority=priority,
        route_to=route_to,
        escalate=escalate,
    )

    return {
        "priority": priority,
        "route_to": route_to,
        "escalate": escalate,
        "reason": reason,
    }


if __name__ == "__main__":
    sample_decision = make_decision(
        category="billing",
        urgency="high",
        sentiment="negative",
        risk_score=0.7956,
        user_tier="premium",
    )

    print(sample_decision)