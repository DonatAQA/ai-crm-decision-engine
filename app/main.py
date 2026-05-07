from fastapi import FastAPI

from app.schemas import TicketRequest, DecisionResponse
from app.service import process_ticket
from src.monitoring.metrics import get_metrics


app = FastAPI(
    title="AI CRM Decision Engine",
    version="1.0.0",
)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return get_metrics()


@app.post("/decision", response_model=DecisionResponse)
def make_decision_endpoint(request: TicketRequest):
    result = process_ticket(request.dict())

    return result