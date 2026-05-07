# AI CRM Decision Engine

An end-to-end AI system that processes customer support messages and automatically makes business decisions using LLMs, Machine Learning, and decision logic.

---

## 🚀 Overview

This project simulates a production-style AI pipeline used in CRM systems.

It combines:
- LLM-based text understanding
- ML-based risk scoring
- Rule-based decision engine
- FastAPI backend
- A/B testing between models
- Logging, metrics, and testing

---

## ⚙️ How it works

Customer message  
↓  
LLM (extracts structured data)  
↓  
category / urgency / sentiment  
↓  
ML model (risk scoring)  
↓  
risk_score  
↓  
Decision engine  
↓  
priority / routing / escalation  

---

## 📦 Example

### Input

{
  "message": "I was charged twice and nobody is responding",
  "user_tier": "premium",
  "history_tickets": 4,
  "tenure_months": 18,
  "monthly_spend": 120
}

### Output

{
  "category": "billing",
  "urgency": "high",
  "sentiment": "negative",
  "risk_score": 0.79,
  "model_used": "logreg",
  "priority": "urgent",
  "route_to": "billing_team",
  "escalate": true,
  "reason": "Urgent priority assigned because the ticket is categorized as billing, urgency is high, sentiment is negative, user tier is premium, and predicted escalation risk is 0.79. Routed to billing_team. Escalation required: True."
}

---

## 🧠 Features

- LLM-based classification (OpenAI API)
- ML pipeline with Logistic Regression (baseline) and XGBoost (advanced model)
- A/B testing between models (70/30 split)
- Feature engineering
- Threshold-based decision logic
- FastAPI backend
- Logging and metrics
- Unit tests with pytest

---

## 🏗 Project structure

app/ — FastAPI app, service layer, schemas  
src/ — ML, LLM, decision logic, monitoring  
tests/ — unit tests  
artifacts/ — trained models  
data/ — dataset  

---

## 🧪 Running locally

1. Install dependencies  
pip install -r requirements.txt  

2. Create .env file  
OPENAI_API_KEY=your_key_here  

3. Train models  
python -m src.ml.train_model  

4. Run API  
uvicorn app.main:app --reload  

Open: http://127.0.0.1:8000/docs  

---

## 🧪 Run tests

pytest  

---

## 📊 Metrics

Basic observability:
- request count
- error count
- latency tracking
- model usage tracking

---

## 🧠 Design decisions

- Used predict_proba instead of predict to enable threshold-based decision making  
- Saved full ML pipeline for consistent preprocessing  
- Implemented LLM parsing with fallback handling  
- Introduced A/B testing instead of relying only on offline metrics  
- Separated API layer from business logic  

---

## 🔥 Key takeaway

This project demonstrates how to build a real-world AI system:
- integrates LLM + ML  
- handles unreliable components (LLM)  
- supports experimentation (A/B testing)  
- exposes a production-style API  

---

## 📌 Author

Machine Learning / AI Engineer project focused on production-ready systems.