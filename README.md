# DocMind — RAG Chatbot

> Document Q&A with LangChain + ChromaDB + OpenAI/Gemini + LLM-as-Judge Eval

---

## Architecture

```
PDF Upload
    │
    ▼
┌─────────────────────────────────────────────┐
│                 Ingestion Pipeline           │
│  PDF → pdfplumber → pages                   │
│  pages → RecursiveCharacterTextSplitter      │
│  chunks → OpenAI/Gemini Embeddings           │
│  vectors → ChromaDB (persisted on disk)     │
└─────────────────────────────────────────────┘
    │                               ▲
    ▼                               │
 ChromaDB ─── similarity search ───┘
    │
    ▼
┌─────────────────────────────────────────────┐
│              RAG Chain                       │
│  User Question                               │
│     → embed query                           │
│     → retrieve top-K chunks                 │
│     → build grounded prompt                 │
│     → OpenAI/Gemini LLM                     │
│     → answer + citations                    │
└─────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────┐
│           Eval Layer (optional)              │
│  Faithfulness:      Is it grounded?         │
│  Answer Relevancy:  Does it answer the Q?   │
│  Context Precision: Are chunks useful?       │
│  Completeness:      Does it cover all?      │
│  ──────────────────────────────────         │
│  Composite score (0–10) + letter grade      │
└─────────────────────────────────────────────┘
```

---

## Quick Start

### 1. Clone & install

```bash
cd backend
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env — add your API key
```

Minimal `.env`:
```
OPENAI_API_KEY=sk-...
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
```

For Gemini:
```
GOOGLE_API_KEY=AIza...
LLM_PROVIDER=gemini
LLM_MODEL=gemini-1.5-flash
EMBEDDING_MODEL=models/text-embedding-004
```

### 3. Start the API

```bash
cd backend
python main.py
# → http://localhost:8000
# → http://localhost:8000/docs  (Swagger UI)
```

### 4. Open the UI

Open `frontend/index.html` in your browser (no build step needed).

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check + config |
| POST | `/upload` | Upload & ingest a PDF |
| GET | `/documents` | List indexed documents |
| DELETE | `/documents/{doc_id}` | Remove document + all its chunks |
| POST | `/chat` | Ask a question (RAG) |
| POST | `/eval/batch` | Batch evaluate a test set |

### Chat request

```json
POST /chat
{
  "question": "What are the key findings?",
  "eval_mode": true,
  "chat_history": [
    {"human": "Who authored this?", "assistant": "Dr. Jane Smith."}
  ]
}
```

### Batch eval request

```json
POST /eval/batch
{
  "test_cases": [
    {
      "question": "What is the conclusion?",
      "answer": "The study concludes...",
      "chunks": ["...retrieved chunk 1...", "...chunk 2..."],
      "ground_truth": "The correct answer is..."
    }
  ]
}
```

---

## Eval Metrics

All scored 0–10 by an LLM judge.

| Metric | Weight | What it measures |
|--------|--------|-----------------|
| Faithfulness | 35% | Answer is grounded in retrieved context |
| Answer Relevancy | 30% | Answer directly addresses the question |
| Context Precision | 20% | Retrieved chunks are actually useful |
| Completeness | 15% | Answer covers all relevant aspects |

**Composite** = weighted average → letter grade (A–F)

---

## Project Structure

```
rag-chatbot/
├── backend/
│   ├── main.py          # FastAPI server + all endpoints
│   ├── ingest.py        # PDF parsing → chunking → embedding → ChromaDB
│   ├── rag.py           # Retrieval-augmented generation chain
│   ├── evaluator.py     # LLM-as-judge eval on 4 dimensions
│   └── requirements.txt
├── frontend/
│   └── index.html       # Single-file UI (no build needed)
├── data/
│   ├── uploads/         # Uploaded PDFs stored here
│   └── chroma_db/       # ChromaDB persistent vector store
├── .env.example
└── README.md
```

---

## Tuning Guide

### Chunking (ingest.py)

| Setting | Default | When to change |
|---------|---------|----------------|
| `CHUNK_SIZE` | 1000 | Larger = more context per chunk, less precision |
| `CHUNK_OVERLAP` | 200 | Higher = less chance of splitting key sentences |

Rule of thumb: for dense academic papers use 800/150; for long narrative docs use 1200/250.

### Retrieval (rag.py)

| Setting | Default | Notes |
|---------|---------|-------|
| `TOP_K` | 5 | Increase for complex multi-part questions |
| `SCORE_THRESHOLD` | 0.3 | Lower = retrieve more (noisier); raise if off-topic results |

### Model selection

| Use case | Recommendation |
|----------|---------------|
| Budget / fast | `gpt-4o-mini` + `text-embedding-3-small` |
| Best quality | `gpt-4o` + `text-embedding-3-large` |
| Google stack | `gemini-1.5-pro` + `models/text-embedding-004` |

---

## Week 2 Extensions

- [ ] **Streaming** — SSE endpoint for token-by-token responses
- [ ] **Hybrid search** — BM25 + semantic re-ranking (ChromaDB doesn't support natively; add a BM25 layer)
- [ ] **Metadata filtering** — filter by document or date range in queries
- [ ] **Multi-modal** — extract and describe images from PDFs (GPT-4o vision)
- [ ] **RAGAS eval** — use real RAGAS library with ground-truth test sets
- [ ] **Auth** — API key protection + per-user document collections
- [ ] **Docker** — `docker-compose.yml` for one-command deploy
