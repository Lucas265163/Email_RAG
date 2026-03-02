"""
Phase 2: RAG-Powered Email Chatbot
====================================
Loads the embedded email database from Phase 1, then lets the user
ask natural-language questions about their inbox.

Pipeline: Query Transform → Embedding Search (Top-K) → Context Stuffing → Answer

Usage:
    python phase2_chatbot.py
"""

import json
import logging

import config
from email_client import (
    client,
    get_embedding,
    calculate_similarity,
    _call_with_retry,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ==========================================
# DATABASE LOADER
# ==========================================
def load_database(filepath: str = None) -> list[dict]:
    """Loads the email database created by Phase 1."""
    filepath = filepath or config.DATABASE_PATH
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            db = json.load(f)
        logger.info(f"Loaded {len(db)} records from '{filepath}'.")
        return db
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Database '{filepath}' not found. Please run Phase 1 first:\n"
            f"  python phase1_processor.py"
        )


# ==========================================
# STEP 1: QUERY TRANSFORMATION (FROM advanced_phase2.py)
# ==========================================
def transform_query(raw_input: str) -> str:
    """
    Strips conversational fluff and extracts pure search keywords.

    Example:
        Input:  "Hey, do you remember that email about my final project deadline?"
        Output: "final project deadline"
    """
    if not raw_input or not raw_input.strip():
        return raw_input

    system_prompt = """
    You are a search query extraction engine.
    The user will give you a conversational prompt.
    Extract ONLY the core search keywords related to finding an email.
    Do not reply with sentences. Output ONLY the keywords.
    """

    try:
        response = _call_with_retry(
            client.chat.completions.create,
            model=config.CHAT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": raw_input},
            ],
            temperature=config.TRANSFORM_TEMPERATURE,
        )
        clean = response.choices[0].message.content.strip()
        logger.info(f"Transformed query: '{raw_input}' → '{clean}'")
        return clean
    except Exception as e:
        logger.warning(f"Query transformation failed, using raw input: {e}")
        return raw_input


# ==========================================
# STEP 2: TOP-K RETRIEVAL (FROM advanced_phase2.py)
# ==========================================
def retrieve_top_k(query: str, database: list[dict], k: int = None) -> list[dict]:
    """
    Embeds the query and returns the K most similar emails from the database.
    """
    k = k or config.TOP_K
    query_vector = get_embedding(query)

    scored = []
    for email in database:
        score = calculate_similarity(query_vector, email["embedding"])
        scored.append((score, email))

    # Sort descending by similarity score
    scored.sort(key=lambda x: x[0], reverse=True)

    results = []
    for i in range(min(k, len(scored))):
        score, email_data = scored[i]
        results.append(email_data)
        logger.info(
            f"Retrieved: {email_data['id']} from {email_data['sender']} "
            f"(score: {score:.3f})"
        )

    return results


# ==========================================
# STEP 3: ANSWER GENERATION WITH CITATIONS
# ==========================================
def generate_answer(
    user_input: str,
    top_emails: list[dict],
    conversation_history: list[dict] = None,
) -> str:
    """
    Generates a grounded answer using retrieved email context.
    Supports optional conversation history for follow-up questions.
    """
    # Build the context block from retrieved emails
    context_block = ""
    for idx, email in enumerate(top_emails):
        context_block += f"\n--- EMAIL {idx + 1} (ID: {email['id']}) ---\n"
        context_block += (
            f"Date: {email['date']}\n"
            f"Sender: {email['sender']}\n"
            f"Subject: {email['subject']}\n"
            f"Category: {email.get('category', 'N/A')}\n"
            f"Body: {email['body']}\n"
        )

    system_prompt = f"""
    You are an intelligent email assistant.
    Answer the user's question using ONLY the provided email context.

    RULES:
    1. If the answer is NOT in the context, say: "I couldn't find that in your emails."
    2. If information spans multiple emails, synthesize it into one coherent answer.
    3. ALWAYS cite your source at the end of relevant sentences like this: [ID: email_001].
    4. Be concise but complete.

    EMAIL CONTEXT:
    {context_block}
    """

    # Build message list
    messages = [{"role": "system", "content": system_prompt}]

    if conversation_history:
        # Only keep last 6 messages to avoid exceeding token limits
        messages.extend(conversation_history[-6:])

    messages.append({"role": "user", "content": user_input})

    response = _call_with_retry(
        client.chat.completions.create,
        model=config.CHAT_MODEL,
        messages=messages,
        temperature=config.GENERATION_TEMPERATURE,
    )

    return response.choices[0].message.content


# ==========================================
# MAIN CHAT LOOP
# ==========================================
if __name__ == "__main__":
    db = load_database()

    print("\n" + "=" * 50)
    print("📬 Email RAG Copilot — Phase 2")
    print("   Ask anything about your inbox. Type 'quit' to exit.")
    print("=" * 50 + "\n")

    # NEW: Conversation history for follow-up questions
    conversation_history: list[dict] = []

    while True:
        user_text = input("You: ").strip()

        # Input validation
        if not user_text:
            print("(Please type a question.)\n")
            continue

        if user_text.lower() in ("quit", "exit"):
            print("Goodbye! 👋")
            break

        try:
            # Full RAG pipeline
            clean_query = transform_query(user_text)
            top_emails = retrieve_top_k(clean_query, db)
            answer = generate_answer(user_text, top_emails, conversation_history)

            # Save conversation turns for follow-up context
            conversation_history.append({"role": "user", "content": user_text})
            conversation_history.append({"role": "assistant", "content": answer})

            print(f"\nCopilot: {answer}\n")
            print("-" * 50)

        except Exception as e:
            # Graceful error handling in the chat loop.
            logger.error(f"Error processing question: {e}")
            print("\nCopilot: Sorry, something went wrong. Please try again.\n")
            print("-" * 50)