"""Optional live Groq check; disabled unless the user explicitly opts in."""

import os

import pytest
from dotenv import load_dotenv

from app.rag.llm import GroqChatService


@pytest.mark.skipif(
    os.environ.get("EDUTECH_RUN_GROQ_INTEGRATION") != "1",
    reason="Set EDUTECH_RUN_GROQ_INTEGRATION=1 to call the configured Groq model.",
)
def test_live_groq_model_check_and_completion():
    load_dotenv()
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    assert api_key, "Set GROQ_API_KEY only when explicitly enabling this live test."
    model = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
    provider = GroqChatService(api_key=api_key, model=model, timeout=60, max_retries=1)
    details = provider.verify_model()
    assert details.model_identifier == model
    answer = provider.generate(
        [
            {"role": "system", "content": "Answer in one short sentence."},
            {"role": "user", "content": "What is the chemical symbol for water?"},
        ],
        max_completion_tokens=128,
        estimated_input_tokens=64,
    )
    assert answer
