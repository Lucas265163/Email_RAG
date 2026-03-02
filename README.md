# 📬 Email RAG — AI Inbox Copilot

An AI-powered email assistant that uses **Retrieval-Augmented Generation (RAG)** to summarize, categorize, and answer questions about your inbox.

## What It Does

| Phase | Description |
|-------|-------------|
| **Phase 1 — Ingestion** | Reads emails → summarizes & categorizes each one with GPT-4o → generates embedding vectors → saves everything to a local JSON database |
| **Phase 2 — Chat** | User asks a natural-language question → system transforms the query → retrieves the most relevant emails via cosine similarity → generates a grounded answer with citations |

## Architecture

```
User Question
     │
     ▼
┌─────────────────┐
│ Query Transform  │  ← strips small talk, extracts search keywords
└────────┬────────┘
         ▼
┌─────────────────┐
│ Embedding + Search │  ← cosine similarity against email vectors
└────────┬────────┘
         ▼
┌─────────────────┐
│ Context Stuffing  │  ← top-K emails injected into the prompt
└────────┬────────┘
         ▼
┌─────────────────┐
│ GPT-4o Generation │  ← final answer with [ID: email_xxx] citations
└─────────────────┘
```

## Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/Lucas265163/Email_RAG.git
cd Email_RAG

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
cp .env.example .env
# Edit .env and paste your GitHub token

# 5. Run Phase 1 (process & embed emails)
python phase1_processor.py

# 6. Run Phase 2 (chat with your inbox)
python phase2_chatbot.py
```

## Tech Stack

- **LLM**: GPT-4o via GitHub Models
- **Embeddings**: text-embedding-3-small (1,536 dimensions)
- **Retrieval**: Cosine similarity with Top-K selection
- **Storage**: Local JSON (designed to be swapped for a vector DB later)

## Future Improvements

- [ ] Connect to real Gmail API via OAuth2
- [ ] Replace JSON storage with a vector database (Pinecone / ChromaDB)
- [ ] Add a web UI with Streamlit or Gradio
- [ ] Support multi-turn conversation memory with sliding window
- [ ] Add email priority scoring based on category + sender history