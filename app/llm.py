import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

if os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]


def get_llm(temperature: float = 0.0, structured_schema=None):
    """
    Returns a resilient LLM runnable:
    1. Tries Groq first for low latency.
    2. Fails over to Gemini on 429 rate limits, 5xx errors, or timeouts.
    """
    groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

    primary = ChatGroq(
        model=groq_model,
        temperature=temperature,
        timeout=8.0,
        max_retries=1,
    )

    fallback = ChatGoogleGenerativeAI(
        model=gemini_model,
        temperature=temperature,
        timeout=15.0,
        max_retries=1,
    )

    if structured_schema is not None:
        primary = primary.with_structured_output(structured_schema)
        fallback = fallback.with_structured_output(structured_schema)

    return primary.with_fallbacks([fallback])
