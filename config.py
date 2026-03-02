"""
Centralized configuration for the Email RAG pipeline.

WHY THIS FILE EXISTS:
Before, model names and settings were hardcoded and scattered across
multiple files. If you wanted to switch models, you'd have to hunt
through every file. Now everything lives in one place.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ==========================================
# API CONFIGURATION
# ==========================================
API_BASE_URL = "https://models.inference.ai.azure.com"
API_KEY = os.getenv("GITHUB_TOKEN")

# ==========================================
# MODEL CONFIGURATION
# ==========================================
CHAT_MODEL = "gpt-4o"
EMBEDDING_MODEL = "text-embedding-3-small"

# ==========================================
# RAG PIPELINE SETTINGS
# ==========================================
# How many top results to retrieve when answering a question.
# 2 is good for a small inbox; increase to 3-5 for larger datasets.
TOP_K = 3

# Controls randomness in AI output. Lower = more deterministic.
# We keep this low because we want reliable, repeatable JSON output.
ANALYSIS_TEMPERATURE = 0.1
GENERATION_TEMPERATURE = 0.2  # Slightly higher for natural-sounding answers
TRANSFORM_TEMPERATURE = 0.0  # Zero creativity for keyword extraction

# ==========================================
# FILE PATHS
# ==========================================
DATABASE_PATH = "email_database.json"
SAMPLE_DATA_PATH = "sample_data/sample_emails.json"

# ==========================================
# RETRY SETTINGS (NEW)
# ==========================================
# If the API call fails (timeout, rate limit, etc.), how many times to retry.
MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 2