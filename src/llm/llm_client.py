import os

from openai import OpenAI

from src.llm.prompts import SYSTEM_PROMPT, build_prompt
from src.llm.parser import parse_llm_response
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def analyze_message(message: str) -> dict:
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(message)},
            ],
        )

        content = response.choices[0].message.content

        parsed = parse_llm_response(content)

        return parsed

    except Exception:
        # fallback if API fails
        return {
            "category": "other",
            "urgency": "low",
            "sentiment": "neutral",
        }


if __name__ == "__main__":
    message = "I was charged twice and nobody is responding"

    result = analyze_message(message)

    print(result)