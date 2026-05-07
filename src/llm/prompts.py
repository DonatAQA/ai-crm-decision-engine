SYSTEM_PROMPT = """
You are an AI assistant that analyzes customer support messages.

Your task is to extract structured information from the message.

Return ONLY valid JSON with the following fields:
- category: one of ["billing", "technical", "account", "other"]
- urgency: one of ["low", "medium", "high"]
- sentiment: one of ["positive", "neutral", "negative"]

Do not include any explanation.
Do not include text outside JSON.
"""


def build_prompt(message: str) -> str:
    return f"""
Analyze the following customer message:

Message:
"{message}"

Return the result as JSON.
"""