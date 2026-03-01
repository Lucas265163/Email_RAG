import json
import math
import logging
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()
# ==========================================
# 1. ENTERPRISE SETUP & LOGGING
# ==========================================
# In production, we NEVER use print(). We use logging so we can track errors on a server.
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize the Universal Remote
client = OpenAI(
    base_url="https://models.inference.ai.azure.com",
    api_key= os.getenv("GITHUB_TOKEN")  # <-- PASTE YOUR TOKEN HERE
)

# ==========================================
# 2. CORE MATH & DATABASE FUNCTIONS
# ==========================================
def calculate_similarity(vec1, vec2):
    """Calculates Cosine Similarity."""
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    magnitude1 = math.sqrt(sum(a * a for a in vec1))
    magnitude2 = math.sqrt(sum(b * b for b in vec2))
    if magnitude1 == 0 or magnitude2 == 0: return 0.0
    return dot_product / (magnitude1 * magnitude2)

def load_database(filepath="email_database.json"):
    """Loads the database with enterprise error handling."""
    try:
        with open(filepath, "r") as f:
            db = json.load(f)
            logger.info(f"Successfully loaded {len(db)} records from database.")
            return db
    except FileNotFoundError:
        logger.error(f"Critical Error: Database '{filepath}' not found. Please run Phase 1.")
        exit(1)

# ==========================================
# 3. ADVANCED RAG PIPELINE COMPONENTS
# ==========================================
def transform_query(raw_user_input):
    """
    STEP 1: QUERY TRANSFORMATION
    Strips away small talk and extracts pure search keywords.
    """
    logger.info("Transforming user query...")
    system_prompt = """
    You are a search query extraction engine. 
    The user will give you a conversational prompt. 
    Extract ONLY the core search keywords related to finding an email. 
    Do not reply with sentences. Output ONLY the keywords.
    """
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": raw_user_input}
            ],
            temperature=0.0 # Absolutely zero creativity allowed here
        )
        clean_query = response.choices[0].message.content.strip()
        logger.info(f"Transformed Query: '{clean_query}'")
        return clean_query
    except Exception as e:
        logger.error(f"Failed to transform query: {e}")
        return raw_user_input # Fallback to raw input if the API fails

def retrieve_top_k(clean_query, database, k=2):
    """
    STEP 2: TOP-K RETRIEVAL
    Finds the top K most relevant emails, rather than just the single best one.
    """
    logger.info(f"Embedding query and fetching Top-{k} results...")
    
    # 1. Embed the clean query
    res = client.embeddings.create(input=clean_query, model="text-embedding-3-small")
    query_vector = res.data[0].embedding
    
    # 2. Score EVERY email in the database
    scored_emails = []
    for email in database:
        score = calculate_similarity(query_vector, email["embedding"])
        # We append a tuple: (score, email_data)
        scored_emails.append((score, email))
        
    # 3. Sort the list by the score in descending order (highest score first)
    scored_emails.sort(key=lambda x: x[0], reverse=True)
    
    # 4. Return ONLY the top K results
    top_results = []
    for i in range(min(k, len(scored_emails))):
        score, email_data = scored_emails[i]
        top_results.append(email_data)
        logger.info(f"Retrieved Document ID: {email_data['id']} (Score: {score:.3f})")
        
    return top_results

def generate_enterprise_answer(user_input, top_emails):
    """
    STEP 3: CONTEXT STUFFING & GENERATION
    Feeds multiple emails into the prompt and forces citations.
    """
    logger.info("Generating final answer with citations...")
    
    # 1. Build the massive Context Block (Stuffing)
    context_block = ""
    for idx, email in enumerate(top_emails):
        context_block += f"\n--- EMAIL {idx + 1} (ID: {email['id']}) ---\n"
        context_block += f"Date: {email['date']}\nSender: {email['sender']}\nBody: {email['body']}\n"
        
    # 2. The Strict Enterprise Prompt
    system_prompt = f"""
    You are a highly secure, corporate email assistant.
    Answer the user's question using ONLY the provided email context.
    
    CRITICAL RULES:
    1. If the answer is not in the context, you MUST say: "I cannot find this information."
    2. You MUST synthesize information if it appears across multiple emails.
    3. You MUST cite your sources. End your sentences with the Email ID in brackets, like this: [ID: email_001].
    
    CONTEXT DATA:
    {context_block}
    """
    
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input}
        ],
        temperature=0.1
    )
    
    return response.choices[0].message.content

# ==========================================
# 4. THE MAIN APPLICATION LOOP
# ==========================================
if __name__ == "__main__":
    db = load_database()
    print("\n" + "="*50)
    print("🔒 Enterprise Inbox Copilot Online.")
    print("Type 'exit' to quit. Try rambling or asking complex questions!")
    print("="*50 + "\n")
    
    while True:
        user_text = input("User: ")
        if user_text.lower() in ['quit', 'exit']: break
        
        # Pipeline Execution
        clean_search_term = transform_query(user_text)
        retrieved_docs = retrieve_top_k(clean_search_term, db, k=2) # Grab top 2 emails
        final_answer = generate_enterprise_answer(user_text, retrieved_docs)
        
        print(f"\nCopilot:\n{final_answer}\n")
        print("-" * 50)