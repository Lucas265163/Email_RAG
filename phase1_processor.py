"""
Phase 1: Email Ingestion Pipeline
==================================
Reads raw emails → summarizes & categorizes each one with GPT-4o
→ generates embedding vectors → saves everything to a local JSON database.

Run this before Phase 2.

Usage:
    python phase1_processor.py
"""

import logging
import json
import config
from email_client import client, get_embedding, parse_ai_json, _call_with_retry

# NEW: Using logging instead of bare print() for pipeline status
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ==========================================
# DATA LOADING (CHANGED: data moved out of this file)
# ==========================================
def load_sample_emails(filepath: str = None) -> list[dict]:
    """
    Loads email data from a JSON file.
    """
    filepath = filepath or config.SAMPLE_DATA_PATH
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            emails = json.load(f)
        logger.info(f"Loaded {len(emails)} emails from '{filepath}'.")
        return emails
    except FileNotFoundError:
        logger.error(f"Email data file not found: '{filepath}'")
        raise
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in '{filepath}': {e}")
        raise


# ==========================================
# ENGINE: SUMMARIZER & CATEGORIZER
# ==========================================
def analyze_email(email_text: str) -> dict:
    """
    Uses GPT-4o to produce a category and one-sentence summary.
    """
    if not email_text or not email_text.strip():
        logger.warning("Received empty email text; returning default analysis.")
        return {"category": "Unknown", "summary": "Empty email body."}

    system_prompt = """
    You are an intelligent email assistant. Read the user's email.
    You must output your answer strictly in JSON format like this:
    {
        "category": "[Choose one: School, Work, Personal, Finance, Spam]",
        "summary": "[A 1-sentence summary of the email]"
    }
    Output absolutely nothing else except the JSON block.
    """
    # NEW: Added "Finance" category — the original only had School/Work/Personal/Spam,
    # which meant billing emails (like AWS invoices) had nowhere logical to go.

    response = _call_with_retry(
        client.chat.completions.create,
        model=config.CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": email_text},
        ],
        temperature=config.ANALYSIS_TEMPERATURE,
    )

    raw_output = response.choices[0].message.content

    # CHANGED: was `json.loads(raw_output)` — now uses safe parser
    return parse_ai_json(raw_output)


# ==========================================
# PIPELINE ORCHESTRATOR 
# ==========================================
def run_pipeline(emails: list[dict], output_path: str = None) -> list[dict]:
    """
    Processes a list of emails through the full Phase 1 pipeline.
    """
    output_path = output_path or config.DATABASE_PATH
    database_records = []
    failed_count = 0

    for email in emails:
        sender = email.get("sender", "Unknown")
        logger.info(f"Processing email from: {sender}...")

        # Per-email try/except so one bad email doesn't stop the whole batch.
        try:
            # Step 1: Summarize & categorize
            analysis = analyze_email(email.get("body", ""))
            logger.info(f"  Category: [{analysis['category']}]")
            logger.info(f"  Summary:  {analysis['summary']}")

            # Step 2: Generate embedding vector
            embedding = get_embedding(email.get("body", ""))

            # Step 3: Build the combined record
            record = {
                "id": email["id"],
                "sender": sender,
                "date": email.get("date", ""),
                "subject": email.get("subject", ""),
                "body": email.get("body", ""),
                "category": analysis["category"],
                "summary": analysis["summary"],
                "embedding": embedding,
            }
            database_records.append(record)

        except Exception as e:
            failed_count += 1
            logger.error(f"Failed to process email '{email.get('id', '?')}': {e}")
            # Continue processing the rest instead of crashing
            continue

    # Save to disk
    with open(output_path, "w", encoding="utf-8") as db_file:
        json.dump(database_records, db_file, indent=2)

    logger.info(
        f"Phase 1 complete. "
        f"Processed: {len(database_records)}, Failed: {failed_count}, "
        f"Saved to: '{output_path}'"
    )
    return database_records


# ==========================================
# ENTRY POINT
# ==========================================
if __name__ == "__main__":
    logger.info("🚀 Starting Email RAG — Phase 1 Ingestion Pipeline...\n")
    emails = load_sample_emails()
    run_pipeline(emails)