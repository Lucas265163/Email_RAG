import json
import math
from openai import OpenAI
import os

# ==========================================
# SETUP
# ==========================================
client = OpenAI(
    base_url="https://models.inference.ai.azure.com",
    api_key=os.getenv("GITHUB_TOKEN")  # <-- PASTE YOUR TOKEN HERE
)

# ==========================================
# HELPER FUNCTIONS (MATH & EMBEDDINGS)
# ==========================================
def get_embedding(text):
    """Turns the user's search question into a mathematical vector."""
    response = client.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )
    return response.data[0].embedding

def calculate_similarity(vec1, vec2):
    """
    Pure Python Cosine Similarity.
    This compares two lists of numbers and returns a score from -1.0 to 1.0.
    1.0 means the texts mean the exact same thing!
    """
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    magnitude1 = math.sqrt(sum(a * a for a in vec1))
    magnitude2 = math.sqrt(sum(b * b for b in vec2))
    return dot_product / (magnitude1 * magnitude2)

# ==========================================
# MAIN CHATBOT LOOP (ENGINE 3: RAG)
# ==========================================
if __name__ == "__main__":
    print("📂 Loading email database into memory...")
    
    # 1. Load the database we created in Phase 1
    try:
        with open("email_database.json", "r") as db_file:
            email_database = json.load(db_file)
        print(f"✅ Loaded {len(email_database)} emails successfully!\n")
    except FileNotFoundError:
        print("❌ Error: Could not find 'email_database.json'. Did you run Phase 1?")
        exit()

    print("🤖 AI Inbox Copilot is online! Type 'quit' to exit.")
    print("-" * 50)

    # 2. Start the infinite chat loop
    while True:
        # Get the question from the user in the terminal
        user_question = input("\nYou: ")
        
        if user_question.lower() in ['quit', 'exit']:
            print("Goodbye!")
            break

        print("[🔍 Converting your question to math & searching database...]")
        
        # 3. Embed the user's question
        question_vector = get_embedding(user_question)
        
        best_score = -1.0
        best_email = None
        
        # 4. Search the database (The 'R' in RAG)
        for email in email_database:
            # Compare the question's math to the saved email's math
            score = calculate_similarity(question_vector, email["embedding"])
            
            # Keep track of the highest score
            if score > best_score:
                best_score = score
                best_email = email
                
        # 5. Let the user know what we found behind the scenes
        print(f"[✅ Found matching email from '{best_email['sender']}' with similarity score: {best_score:.2f}]")

        # 6. Augment the Prompt (The 'A' in RAG)
        # We inject the raw email body, sender, and date into the prompt!
        augmented_prompt = f"""
        You are an intelligent email assistant.
        The user has asked a question about their inbox.
        Answer their question using ONLY the context provided below.
        If the answer is not in the context, say "I cannot find this in your emails."
        
        --- EMAIL CONTEXT ---
        From: {best_email['sender']}
        Date: {best_email['date']}
        Category: {best_email['category']}
        Body: {best_email['body']}
        ---------------------
        
        User Question: {user_question}
        """

        # 7. Generate the final answer (The 'G' in RAG)
        print("[🤖 AI is reading the email and generating your answer...]")
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": augmented_prompt}],
            temperature=0.1 # Keep it low to prevent hallucination!
        )
        
        # Print the final result
        print("\n=> Inbox Copilot:")
        print(response.choices[0].message.content)