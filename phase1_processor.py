import json  # We need this to read and write JSON data (for our database and AI output)
from dotenv import load_dotenv
from openai import OpenAI  # The industry standard AI library
import os

load_dotenv()

# ==========================================
# SETUP: THE UNIVERSAL REMOTE
# ==========================================
# We initialize our client to point to GitHub Models instead of OpenAI.
client = OpenAI(
    base_url="https://models.inference.ai.azure.com",
    api_key=os.getenv("GITHUB_TOKEN")  # <-- PASTE YOUR TOKEN HERE
)

# ==========================================
# DATA: OUR FAKE INBOX
# ==========================================
# Since we aren't connecting to a real Gmail account yet, we simulate an inbox 
# using a list of Python dictionaries. Each dictionary is one email.
incoming_emails = [
    {
        "id": "email_001",
        "sender": "Professor Smith",
        "date": "2026-02-28",
        "subject": "Final Project Assignment",
        "body": "Hello class, your final assignment is to write a 5-page paper on the Ethics of Artificial Intelligence. It must include 3 academic sources. The strict deadline is this Friday at 11:59 PM. Do not be late."
    },
    {
        "id": "email_002",
        "sender": "Nike Promotional",
        "date": "2026-02-28",
        "subject": "HUGE SALE!",
        "body": "Don't miss out! All running shoes are 50% off for the next 24 hours. Click here to buy now!"
    },
    {
        "id": "email_003",
        "sender": "Mom",
        "date": "2026-02-28",
        "subject": "Dinner this weekend?",
        "body": "Hi honey, are you still coming over for dinner on Sunday? Let me know if you want me to make lasagna or chicken. Love you!"
    }
]

# ==========================================
# ENGINE 1: THE SUMMARIZER & CATEGORIZER
# ==========================================
def analyze_email(email_text):
    """
    This function reads an email and forces the AI to output a strict JSON response
    containing a 'category' and a 'summary'. (Module 1 & 2 concepts)
    """
    
    # We use Prompt Engineering to give the AI strict rules.
    # Notice we explicitly tell it to output ONLY JSON. This prevents the AI from
    # saying things like "Sure! Here is your summary:" which would break our code.
    system_prompt = """
    You are an intelligent email assistant. Read the user's email.
    You must output your answer strictly in JSON format like this:
    {
        "category": "[Choose one: School, Work, Personal, Spam]",
        "summary": "[A 1-sentence summary of the email]"
    }
    Output absolutely nothing else except the JSON block.
    """

    # We make the API call to GPT-4o
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": email_text}
        ],
        temperature=0.1 # Low temperature so it doesn't get creative with the JSON format
    )

    # The AI gives us a string of text that looks like JSON.
    ai_output_string = response.choices[0].message.content
    
    # We use Python's json library to convert that string into a real Python dictionary!
    # This allows us to access the data like this: ai_data["category"]
    ai_data = json.loads(ai_output_string)
    
    return ai_data

# ==========================================
# ENGINE 2: THE MEMORY BANK (EMBEDDINGS)
# ==========================================
def get_embedding(text):
    """
    This function takes text and turns it into a mathematical vector (a list of numbers).
    We will use this later in Phase 2 for RAG searching! (Module 3 concept)
    """
    response = client.embeddings.create(
        input=text,
        model="text-embedding-3-small" # The special math-only model
    )
    # response.data[0].embedding is just a massive list of 1,536 numbers.
    return response.data[0].embedding


# ==========================================
# MAIN EXECUTION: RUNNING THE PIPELINE
# ==========================================
if __name__ == "__main__":
    print("🚀 Starting AI Inbox Copilot - Phase 1...\n")
    
    # We will store all our processed emails in this empty list
    database_records = []

    # Let's loop through every email in our fake inbox
    for email in incoming_emails:
        print(f"📧 Processing email from: {email['sender']}...")
        
        # 1. Run Engine 1: Get the category and summary
        analysis = analyze_email(email["body"])
        
        # We print a beautiful "Daily Briefing" to the screen for the user
        print(f"   => Category: [{analysis['category']}]")
        print(f"   => Summary:  {analysis['summary']}\n")
        
        # 2. Run Engine 2: Turn the email body into Math (Embeddings)
        # We do this silently in the background so the RAG system can use it later.
        vector_math = get_embedding(email["body"])
        
        # 3. Create a master record combining everything we know about this email
        record = {
            "id": email["id"],
            "sender": email["sender"],
            "date": email["date"],
            "subject": email["subject"],
            "body": email["body"],
            "category": analysis["category"],
            "summary": analysis["summary"],
            "embedding": vector_math  # We save the math directly into the database!
        }
        
        # Add this record to our master list
        database_records.append(record)
        
    # 4. Save everything to a permanent file on your computer's hard drive
    # We open a new file called 'email_database.json' in 'write' mode ('w').
    with open("email_database.json", "w") as db_file:
        # We dump our master list into the file, nicely indented.
        json.dump(database_records, db_file, indent=4)
        
    print("✅ Phase 1 Complete!")
    print("📂 All emails have been summarized, categorized, embedded, and saved to 'email_database.json'.")