from pydantic import BaseModel


class TicketRequest(BaseModel):
    message: str
    user_tier: str
    history_tickets: int
    tenure_months: int
    monthly_spend: float


class DecisionResponse(BaseModel):
    category: str
    urgency: str
    sentiment: str
    risk_score: float
    model_used: str
    priority: str
    route_to: str
    escalate: bool
    reason: str