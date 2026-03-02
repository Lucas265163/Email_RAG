"""
Shared OpenAI client and utility functions used by both Phase 1 and Phase 2.

WHY THIS FILE EXISTS:
Before, the OpenAI client was initialized separately in every file,
and `get_embedding()` was copy-pasted in multiple places. This violates
the DRY principle (Don't Repeat Yourself). Now both phases import from
this single source of truth.
"""

import json
import math
import time
import logging

from openai import OpenAI

import config  # Our centralized settings

logger = logging.getLogger(__name__)

# ==========================================
# SINGLE CLIENT INSTANCE
# ==========================================
# We create ONE client that every module imports.
# Before: each file created its own `client = OpenAI(...)`.
client = OpenAI(
    base_url=config.API_BASE_URL,
    api_key=config.API_KEY,
)


# ==========================================
# RETRY WRAPPER (NEW)
# ==========================================
def _call_with_retry(api_func, *args, **kwargs):
    """
    Wraps any API call with retry logic.

    WHY: API calls can fail for many reasons — network timeout, rate limiting,
    server errors. Without retries, one hiccup crashes the whole pipeline.
    In the old code, a single failed API call would throw an unhandled exception.
    """
    last_exception = None
    for attempt in range(1, config.MAX_RETRIES + 1):
        try:
            return api_func(*args, **kwargs)
        except Exception as e:
            last_exception = e
            logger.warning(
                f"API call failed (attempt {attempt}/{config.MAX_RETRIES}): {e}"
            )
            if attempt < config.MAX_RETRIES:
                time.sleep(config.RETRY_DELAY_SECONDS * attempt)  # Exponential-ish backoff
    raise last_exception


# ==========================================
# EMBEDDING FUNCTION (DEDUPLICATED)
# ==========================================
def get_embedding(text: str) -> list[float]:
    """
    Converts text into a 1,536-dimension vector using OpenAI's embedding model.

    CHANGED: This used to be duplicated in phase1_processor.py AND phase2_chatbot.py.
    Now both files import this single version.

    NEW: Added input validation and retry logic.
    """
    if not text or not text.strip():
        raise ValueError("Cannot embed empty text.")

    response = _call_with_retry(
        client.embeddings.create,
        input=text.strip(),
        model=config.EMBEDDING_MODEL,
    )
    return response.data[0].embedding


# ==========================================
# COSINE SIMILARITY (DEDUPLICATED)
# ==========================================
def calculate_similarity(vec1: list[float], vec2: list[float]) -> float:
    """
    Calculates cosine similarity between two vectors.
    Returns a score from -1.0 to 1.0 (1.0 = identical meaning).

    CHANGED: Previously duplicated across files.
    FIXED:   phase2_chatbot.py version had no zero-magnitude check,
             which would cause a ZeroDivisionError on empty embeddings.
    """
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    magnitude1 = math.sqrt(sum(a * a for a in vec1))
    magnitude2 = math.sqrt(sum(b * b for b in vec2))

    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0

    return dot_product / (magnitude1 * magnitude2)


# ==========================================
# SAFE JSON PARSER (NEW)
# ==========================================
def parse_ai_json(raw_text: str) -> dict:
    """
    Safely parses JSON from AI output.

    WHY THIS IS NEEDED:
    Sometimes the AI wraps its JSON in ```json ... ``` markdown fences,
    or adds a sentence before/after the JSON block. The old code did a
    raw `json.loads()` which would crash on any of these edge cases.

    This function strips common wrappers before parsing.
    """
    cleaned = raw_text.strip()

    # Strip markdown code fences if the AI added them
    if cleaned.startswith("```"):
        # Remove opening fence (```json or ```)
        first_newline = cleaned.index("\n")
        cleaned = cleaned[first_newline + 1:]
        # Remove closing fence
        cleaned = cleaned.rsplit("```", 1)[0]
        cleaned = cleaned.strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse AI JSON output: {e}\nRaw text: {raw_text}")
        raise ValueError(
            f"The AI returned invalid JSON. This usually means the prompt "
            f"needs adjustment. Raw output: {raw_text[:200]}..."
        ) from e