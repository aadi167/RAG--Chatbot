# DocMind — RAG Chatbot · Complete Interview Preparation Guide

> A from-scratch-to-in-depth walkthrough of this project: the concepts, the
> architecture, every file, the design decisions, the trade-offs, and the
> questions an interviewer will ask you.

---

## Table of Contents

1. [What This Project Is (30-second pitch)](#1-what-this-project-is)
2. [The Problem RAG Solves — From Scratch](#2-the-problem-rag-solves--from-scratch)
3. [Core Concepts You MUST Know](#3-core-concepts-you-must-know)
4. [High-Level Architecture](#4-high-level-architecture)
5. [Tech Stack & Why Each Piece](#5-tech-stack--why-each-piece)
6. [The Two Pipelines — End to End](#6-the-two-pipelines--end-to-end)
7. [File-by-File Deep Dive](#7-file-by-file-deep-dive)
8. [The Evaluation Layer (your differentiator)](#8-the-evaluation-layer)
9. [Data Flow — A Full Request Traced](#9-data-flow--a-full-request-traced)
10. [Design Decisions & Trade-offs](#10-design-decisions--trade-offs)
11. [Known Limitations & How You'd Fix Them](#11-known-limitations--how-youd-fix-them)
12. [Interview Q&A — Likely Questions](#12-interview-qa)
13. [Glossary](#13-glossary)

---

## 1. What This Project Is

**DocMind** is a **Retrieval-Augmented Generation (RAG) chatbot**. You upload PDF
documents, and then you can ask natural-language questions about their contents.
The system finds the relevant passages in your documents and uses an LLM
(OpenAI's GPT or Google's Gemini) to generate a grounded answer **with page
citations**.

It also has a built-in **quality evaluation layer** — an "LLM-as-judge" that
scores every answer on four dimensions (faithfulness, relevancy, context
precision, completeness) and gives it a letter grade.

**30-second pitch for an interviewer:**

> "DocMind is a document Q&A system built on the RAG pattern. The backend is a
> FastAPI server that ingests PDFs — parsing, chunking, embedding, and storing
> them in a ChromaDB vector database. When a user asks a question, it embeds the
> query, retrieves the most semantically similar chunks, builds a grounded
> prompt, and calls an LLM to answer. What makes it more than a toy is the
> evaluation layer: I use a second LLM call as a judge to score answer quality
> on four metrics, so the system is observable and measurable, not just a
> black box."

---

## 2. The Problem RAG Solves — From Scratch

### Why can't you just ask ChatGPT?

A large language model (LLM) like GPT-4o only "knows" what was in its training
data. It has three hard limitations:

1. **Knowledge cutoff** — it doesn't know anything after its training date.
2. **No private data** — it has never seen your company's PDFs, your resume,
   your internal wiki.
3. **Hallucination** — when it doesn't know, it often makes up a confident,
   plausible-sounding answer.

### Option A: Fine-tuning (the expensive way)

You could retrain the model on your documents. Problems: it's expensive, slow,
must be redone every time documents change, and the model can *still*
hallucinate. Not practical for a "answer questions about these PDFs" use case.

### Option B: RAG (the smart way)

**Retrieval-Augmented Generation** keeps the LLM frozen and instead **feeds it
the relevant information at question time**, inside the prompt.

The mental model:

> Instead of asking the model to *recall* an answer from memory, you give it an
> **open-book exam**. You retrieve the relevant pages and say: "Here are the
> facts. Now answer using only these."

This directly fixes all three problems:
- Knowledge is current (whatever you uploaded).
- It works on private data.
- Hallucination drops sharply because the model is told to answer *only* from
  the provided context.

**RAG = Retrieval (find the right info) + Augmented (stuff it into the prompt) +
Generation (LLM writes the answer).**

---

## 3. Core Concepts You MUST Know

These are the concepts an interviewer will probe. Know them cold.

### 3.1 Embeddings

An **embedding** is a list of numbers (a vector) that represents the *meaning*
of a piece of text. For example, `text-embedding-3-small` turns any text into a
1536-dimensional vector.

The key property: **texts with similar meaning produce vectors that are close
together** in that high-dimensional space. "How do I reset my password?" and
"I forgot my login credentials" land near each other even though they share no
words.

This is what makes **semantic search** possible — searching by meaning, not by
keyword.

### 3.2 Vector Database

A **vector database** stores embeddings and lets you do fast **nearest-neighbor
search**: "give me the K vectors closest to this query vector." This project
uses **ChromaDB**.

Distance is usually measured by **cosine similarity** (the angle between two
vectors). Closer angle = more similar meaning.

Naively comparing the query against every stored vector is O(n). Real vector DBs
use an **ANN (Approximate Nearest Neighbor)** index — ChromaDB uses **HNSW
(Hierarchical Navigable Small World)** graphs — to make this fast and scalable.

### 3.3 Chunking

You can't embed a whole 50-page PDF as one vector — you'd lose all precision,
and it wouldn't fit the embedding model's input limit. So you **split documents
into smaller "chunks"** (here: ~1000 characters each).

**Chunk overlap** (here: 200 chars) means consecutive chunks share some text.
Why? So a sentence or idea that falls on a chunk boundary isn't cut in half and
lost — it appears whole in at least one chunk.

Trade-off:
- **Chunks too big** → retrieval is imprecise, you pull in irrelevant text,
  you waste tokens.
- **Chunks too small** → you lose surrounding context, an idea gets fragmented.

### 3.4 Retrieval (Top-K + Similarity Threshold)

When a question comes in, you embed it and ask the vector DB for the **Top-K**
most similar chunks (here K=5). This project also applies a **score threshold**
(0.3) — chunks below that similarity are discarded, so genuinely irrelevant
results don't get fed to the LLM.

### 3.5 The Grounded Prompt

The retrieved chunks are formatted into a **context block** and inserted into a
**system prompt** that explicitly instructs the model:

> "Answer questions ONLY using the provided context… Never hallucinate… If the
> context doesn't contain enough information, say so."

This is the "augmented" part of RAG. The prompt engineering here is what keeps
answers grounded.

### 3.6 LLM-as-Judge (Evaluation)

How do you know if a RAG answer is *good*? You can't eyeball thousands of
answers. **LLM-as-judge** uses a second LLM call, with a carefully designed
rubric prompt, to *score* the answer. It's a cheap, automatable proxy for human
evaluation.

---

## 4. High-Level Architecture

```
┌──────────────┐         ┌─────────────────────────────────────────┐
│   Browser    │         │           FastAPI Backend                │
│ (index.html) │◄───────►│                                          │
│  - upload    │  HTTP   │  main.py      → routes / API endpoints   │
│  - chat      │  JSON   │  ingest.py    → PDF → chunks → vectors    │
│  - eval UI   │         │  rag.py       → retrieve → prompt → LLM   │
└──────────────┘         │  evaluator.py → LLM-as-judge scoring      │
                         └───────────────┬──────────────┬───────────┘
                                         │              │
                              ┌──────────▼───┐   ┌──────▼──────────┐
                              │   ChromaDB   │   │  OpenAI/Gemini  │
                              │ (local disk, │   │  - embeddings   │
                              │  HNSW index) │   │  - chat LLM     │
                              └──────────────┘   │  - judge LLM    │
                                                 └─────────────────┘
```

- **Frontend**: a single static `index.html` — no build step, no framework.
  Plain HTML/CSS/JS. The FastAPI server itself serves it at `/`.
- **Backend**: 4 Python modules, each with one clear responsibility.
- **ChromaDB**: runs *embedded* (in-process), persists to local disk under
  `data/chroma_db/`. No separate database server to run.
- **External APIs**: OpenAI or Gemini, swappable via one env variable.

The whole thing runs from `python main.py` on `localhost:8000`.

---

## 5. Tech Stack & Why Each Piece

| Layer | Tool | Why this choice |
|---|---|---|
| Web framework | **FastAPI** | Async, automatic OpenAPI/Swagger docs, Pydantic validation built in, modern Python standard for APIs |
| Server | **Uvicorn** | ASGI server FastAPI runs on; `reload=True` for dev hot-reload |
| LLM orchestration | **LangChain** | Standardizes prompts, chains, retrievers, and gives one interface over both OpenAI and Gemini |
| Vector DB | **ChromaDB** | Embedded (no server to manage), persists to disk, dead-simple API — perfect for a single-node app |
| PDF parsing | **pdfplumber** | Reliable per-page text extraction, keeps page numbers (needed for citations) |
| Chunking | **RecursiveCharacterTextSplitter** | Splits on natural boundaries (paragraphs → lines → sentences) before resorting to hard cuts |
| Embeddings + LLM | **OpenAI / Google Gemini** | Hosted, high-quality, no GPU needed; provider is swappable |
| Validation | **Pydantic** | Request/response schemas, automatic 422 errors on bad input |
| Config | **python-dotenv** | Loads `.env` so secrets and tuning knobs stay out of code |

**Key talking point:** the **provider abstraction**. `LLM_PROVIDER=openai` or
`gemini` in `.env` is the *only* thing you change to swap the entire model
backend. Both `ingest.py` and `rag.py` have a `get_embeddings()` / `get_llm()`
factory function that branches on this variable. This is a clean example of the
**Factory pattern** and dependency inversion.

---

## 6. The Two Pipelines — End to End

The whole system is really just **two pipelines**.

### Pipeline 1: Ingestion (happens once per document, on upload)

```
PDF file
  │
  ├─ 1. PARSE      pdfplumber opens the PDF, extracts text page by page.
  │                Each page becomes a LangChain `Document` with metadata
  │                (source filename, page number, total pages, doc_id hash).
  │
  ├─ 2. DEDUPE     A SHA-256 hash of the file content = `doc_id`. If that
  │                doc_id already exists in ChromaDB, skip — don't re-ingest.
  │
  ├─ 3. CHUNK      RecursiveCharacterTextSplitter splits each page into
  │                ~1000-char chunks with 200-char overlap. Chunk index
  │                metadata is added.
  │
  ├─ 4. EMBED      Each chunk's text is sent to the embedding model
  │                (OpenAI/Gemini) → a vector.
  │
  └─ 5. STORE      Chunks + vectors + metadata are written into ChromaDB,
                   which persists to disk under data/chroma_db/.
```

### Pipeline 2: Query (happens on every question)

```
User question
  │
  ├─ 1. EMBED QUERY    The question is embedded with the SAME model used
  │                    for ingestion (this is critical — vectors must live
  │                    in the same space to be comparable).
  │
  ├─ 2. RETRIEVE       ChromaDB returns the Top-K (5) most similar chunks,
  │                    filtered by a similarity score threshold (0.3).
  │
  ├─ 3. BUILD PROMPT   Retrieved chunks → numbered context block →
  │                    inserted into the system prompt. Optional chat
  │                    history (last 3 turns) is appended for follow-ups.
  │
  ├─ 4. GENERATE       The full prompt goes to the chat LLM (temperature
  │                    0.1 → near-deterministic, factual).
  │
  ├─ 5. CITE           Source list is built from chunk metadata
  │                    (filename + page + excerpt), deduplicated.
  │
  └─ 6. EVALUATE       (optional) If eval_mode is on, the answer + context
                       go to the judge LLM → 4 scores + composite + grade.
```

**Why the same embedding model in step 1 of both pipelines matters** — this is a
classic interview gotcha. Embeddings from different models live in different,
incomparable vector spaces. If you embed documents with OpenAI and the query
with Gemini, cosine similarity is meaningless. The code enforces this by reading
`EMBEDDING_MODEL` from the same config in both `ingest.py` and `rag.py`.

---

## 7. File-by-File Deep Dive

```
rag-chatbot-final/
├── backend/
│   ├── main.py          # FastAPI server + all HTTP endpoints + serves UI
│   ├── ingest.py        # Pipeline 1: PDF → chunks → embeddings → ChromaDB
│   ├── rag.py           # Pipeline 2: retrieve → prompt → LLM → answer
│   ├── evaluator.py     # LLM-as-judge: 4-dimension answer scoring
│   ├── check.py         # Pre-flight script: validates .env, keys, deps
│   └── requirements.txt
├── frontend/
│   └── index.html       # Single-file UI (HTML + CSS + JS, no build step)
├── data/
│   ├── uploads/         # Raw uploaded PDFs are saved here
│   └── chroma_db/       # ChromaDB's persistent vector store (SQLite + HNSW)
├── .env                 # Secrets + config (NOT committed)
├── .env.example         # Template for .env
└── README.md
```

### 7.1 `main.py` — The API Layer

The FastAPI application. Responsibilities:

- **App setup**: creates the `FastAPI` app, adds **CORS middleware**
  (`allow_origins=["*"]` — fine for local dev, would be locked down in prod).
- **Serves the frontend**: `GET /` returns `frontend/index.html` directly, so
  there's no separate frontend server. Other static files mount under `/static`.
- **Pydantic models**: `ChatRequest`, `ChatResponse`, `BatchEvalRequest` define
  the API contract. Note the validation: `question` must be 1–2000 chars.
- **Endpoints**:

| Method | Endpoint | What it does |
|---|---|---|
| `GET` | `/health` | Returns status + active provider/model — a sanity check |
| `POST` | `/upload` | Saves the PDF to disk, calls `ingest_pdf()`. Rejects non-PDFs and empty files. On failure, deletes the saved file (cleanup). |
| `GET` | `/documents` | Lists unique indexed documents |
| `DELETE` | `/documents/{doc_id}` | Removes a document and all its chunks |
| `POST` | `/chat` | The main RAG endpoint — calls `query()`, optionally `evaluate()` |
| `POST` | `/eval/batch` | Runs evaluation over a batch of test cases |

- **Error handling**: every endpoint wraps logic in try/except, logs with
  `exc_info=True`, and raises `HTTPException` with a proper status code.
- **Entry point**: `python main.py` launches Uvicorn on port 8000 with hot reload.

**Talking point:** notice the separation — `main.py` does *no* RAG logic itself.
It's a thin HTTP layer that validates input, calls into `ingest`/`rag`/
`evaluator`, and shapes the response. That separation of concerns is deliberate
and makes each module independently testable.

### 7.2 `ingest.py` — The Ingestion Pipeline

Implements Pipeline 1. Key functions:

- **`get_embeddings()`** — factory that returns an OpenAI or Gemini embeddings
  client based on `LLM_PROVIDER`.
- **`parse_pdf(file_path)`** — uses `pdfplumber` to extract text **page by
  page**. Each non-empty page becomes a `Document` with metadata: `source`,
  `file_path`, `page`, `total_pages`, and `doc_id`. Keeping the page number here
  is what enables **citations** later.
- **`_file_hash(file_path)`** — SHA-256 of the file's bytes, truncated to 16
  chars. This is the `doc_id`. Because it's content-based, the *same* file
  uploaded twice produces the *same* id → enables **deduplication**.
- **`chunk_documents(docs)`** — `RecursiveCharacterTextSplitter` with
  `chunk_size=1000`, `chunk_overlap=200`. The `separators` list
  `["\n\n", "\n", ". ", " ", ""]` means it tries to split on paragraph breaks
  first, then line breaks, then sentences, and only as a last resort splits
  mid-word. This preserves semantic units.
- **`get_vector_store(embeddings)`** — returns a `Chroma` instance pointed at the
  persistent directory and the named collection.
- **`ingest_pdf(file_path)`** — orchestrates the whole pipeline: hash → check for
  duplicate → parse → chunk → `add_documents()` (which embeds + stores) → return
  a summary dict.
- **`list_documents()` / `delete_document(doc_id)`** — management functions that
  query/delete by the `doc_id` metadata field.

**Talking point — idempotency:** the duplicate check via content hash means
re-uploading a file is a no-op (`status: "skipped"`), not a source of duplicate
chunks. That's a thoughtful detail interviewers like.

### 7.3 `rag.py` — The RAG Chain

Implements Pipeline 2. Key parts:

- **`SYSTEM_PROMPT`** — the prompt-engineering core. It instructs the model to
  answer *only* from context, cite page numbers, admit when it doesn't know, and
  never hallucinate. The `{context}` placeholder is filled with retrieved chunks.
- **`get_llm()` / `get_embeddings()`** — provider factories.
  `temperature=0.1` → low randomness, because for factual Q&A you want
  consistent, grounded answers, not creativity.
- **`get_retriever()`** — wraps the vector store as a LangChain retriever using
  `search_type="similarity_score_threshold"` with `k=TOP_K` and
  `score_threshold=SCORE_THRESHOLD`. So it returns *at most* 5 chunks, and *only*
  those above the similarity bar.
- **`format_context(docs)`** — formats retrieved chunks into a numbered,
  source-and-page-labelled block: `[1] Source: file.pdf, Page 3\n<text>`.
- **`query(question, chat_history)`** — the main function:
  1. Retrieve chunks for the question.
  2. **If no chunks pass the threshold → return a graceful "I couldn't find
     relevant information" message** (no LLM call, no hallucination).
  3. Build the message list: system prompt (with context) + last 3 turns of
     chat history + the new question.
  4. Run the LangChain chain `prompt | llm | StrOutputParser()` to get the answer.
  5. Build a **deduplicated** source list from chunk metadata.
  6. Return `answer`, `sources`, `chunks` (raw text, for the evaluator), `model`.

**Talking point — the "no relevant docs" path:** this is the anti-hallucination
safety net. If retrieval returns nothing, the system says so instead of letting
the LLM invent an answer. That's a deliberate correctness choice.

**Talking point — chat history:** follow-up questions ("what about the second
one?") need conversational context. The last 6 messages (3 turns) are replayed
into the prompt so the model can resolve references.

### 7.4 `evaluator.py` — The Evaluation Layer

See [Section 8](#8-the-evaluation-layer) for the full breakdown — this is the
project's standout feature.

### 7.5 `check.py` — Pre-flight Check

A small standalone script run *before* starting the server. It validates:
1. `.env` exists.
2. The required API key is set (and not still a placeholder).
3. The `data/uploads` and `data/chroma_db` directories exist (creates them).
4. All required Python packages are importable.

It exits with code 1 and a clear error list if anything's wrong. This is a
**developer-experience / fail-fast** touch — catch config problems immediately
instead of via a confusing crash mid-request.

### 7.6 `frontend/index.html` — The UI

A single self-contained file: HTML structure, a `<style>` block (dark theme,
custom fonts, CSS grid layout), and a `<script>` block with vanilla JS. No
React, no build tooling. Features:

- Drag-and-drop / click PDF upload with a progress bar.
- A document list in the sidebar with delete buttons.
- A chat interface with user/AI bubbles, a typing indicator, and source tags.
- An **Eval Mode toggle** — when on, every answer gets an expandable eval card
  showing the grade, composite score, and the 4 metric bars with reasoning.
- Maintains `chatHistory` client-side and sends the last 6 messages with each
  request so the backend has conversational context.
- Talks to the backend with `fetch()` against the same origin (`API = ''`).

**Talking point:** keeping the frontend as one static file served by the same
FastAPI process means the whole app is *one command to run*. That was a
deliberate simplicity choice for a portfolio/demo project.

---

## 8. The Evaluation Layer

This is what elevates the project from "a RAG tutorial" to "a system you can
trust." Be ready to talk about it in depth.

### The problem it solves

RAG systems fail silently. The LLM always returns *something* fluent. Without
evaluation you have no idea if answers are grounded, relevant, or complete. You
need **observability** for LLM output.

### How it works: LLM-as-judge

For each answer, `evaluator.py` makes **four separate LLM calls**, each with a
specialized rubric prompt, each returning a `{"score": 0-10, "reasoning": "..."}`
JSON object. The judge LLM runs at `temperature=0` for consistency.

### The four metrics

| Metric | Weight | Question it answers | Inputs given to judge |
|---|---|---|---|
| **Faithfulness** | 35% | Is the answer grounded in the retrieved context, with no hallucinated claims? | question, context, answer |
| **Answer Relevancy** | 30% | Does the answer actually address what was asked? | question, answer |
| **Context Precision** | 20% | Were the retrieved chunks actually useful/relevant? (evaluates *retrieval*, not generation) | question, context |
| **Completeness** | 15% | Given the available context, does the answer cover all important aspects? | question, context, answer |

Note the metrics deliberately separate **retrieval quality** (context precision)
from **generation quality** (faithfulness, relevancy, completeness). If answers
are bad, this tells you *which stage* to fix.

### Composite score & grade

```
composite = 0.35·faithfulness + 0.30·relevancy + 0.20·precision + 0.15·completeness
```

Faithfulness is weighted highest because **a confident wrong answer is the worst
failure mode** of a RAG system. The composite maps to a letter grade:
A (≥8.5), B (≥7.5), C (≥6.0), D (≥4.0), F (below).

### Robustness details

- `_run_eval()` strips markdown code fences (` ```json `) the LLM sometimes wraps
  JSON in, then `json.loads()` it.
- If parsing fails or the call errors, it returns `score: 0` with a reason
  instead of crashing the whole request.

### Batch evaluation

`batch_evaluate()` runs the same scoring over a list of test cases and aggregates
average scores per metric — this is how you'd **regression-test** the RAG
system after changing a prompt, the chunk size, or the model.

**Interview gold:** "I built evaluation in from day one because I treat an LLM
feature like any other software — it needs tests and metrics. The four-metric
split also localizes failures: a low context-precision score points at
retrieval/chunking; a low faithfulness score points at the prompt or model."

---

## 9. Data Flow — A Full Request Traced

Let's trace **"What are the key findings?"** with eval mode ON:

1. **Browser** — `sendMessage()` POSTs to `/chat`:
   `{question: "What are the key findings?", eval_mode: true, chat_history: [...]}`
2. **`main.py` `chat()`** — Pydantic validates the body into a `ChatRequest`.
   Calls `query(question, chat_history)`.
3. **`rag.py` `query()`**:
   - `get_retriever()` builds embeddings client + Chroma retriever.
   - The question is embedded → query vector.
   - ChromaDB does HNSW nearest-neighbor search → returns up to 5 chunks above
     similarity 0.3, each with `source`/`page` metadata.
   - `format_context()` numbers them into a context block.
   - Messages assembled: system prompt + context + chat history + question.
   - `prompt | llm | StrOutputParser()` → one call to GPT/Gemini → answer string.
   - Source list built and deduplicated by (source, page).
   - Returns `{answer, sources, chunks, model}`.
4. **`main.py`** — since `eval_mode` is true and chunks exist, calls
   `evaluate(question, answer, chunks)`.
5. **`evaluator.py` `evaluate()`** — 4 judge LLM calls → 4 scores → weighted
   composite → grade. Returns the eval report.
6. **`main.py`** — packs everything into a `ChatResponse` and returns JSON.
7. **Browser** — `addMessage()` renders the answer bubble, the source tags, and
   (because eval data is present) the expandable eval card with grade + bars.

**Cost note for interviews:** with eval ON, one user question = **1 embedding
call + 1 chat call + 4 judge calls = 6 API calls**. That's why eval is a toggle,
not always-on — you'd sample it in production, not run it on every request.

---

## 10. Design Decisions & Trade-offs

Interviewers love "why did you do X instead of Y?" Here are the defensible ones:

| Decision | Why | The trade-off / when it breaks |
|---|---|---|
| **ChromaDB embedded (not Pinecone/Weaviate/pgvector)** | Zero infra — no server, no account, persists to local disk. Perfect for single-node demo. | Doesn't scale horizontally; not multi-tenant; no managed backups. For prod scale you'd move to a hosted vector DB. |
| **Provider abstraction (OpenAI/Gemini factory)** | One env var swaps the whole model backend; avoids vendor lock-in. | Slight indirection; you must ensure embedding model consistency between ingest and query. |
| **Content-hash dedup (`doc_id` = SHA-256)** | Idempotent uploads; re-uploading is a free no-op. | A renamed-but-identical file is treated as the same doc; an edited file is a *new* doc (old chunks linger until deleted). |
| **`temperature=0.1` for chat, `0` for judge** | Factual Q&A wants consistency, not creativity; the judge must be deterministic. | Not suitable if you wanted creative/brainstorming output. |
| **Similarity score threshold (0.3)** | Filters out junk chunks → less noise in the prompt, fewer hallucinations, lower token cost. | Set too high → valid answers get "I couldn't find info." Needs tuning per corpus. |
| **`similarity_score_threshold` retriever** | Returns *only* relevant chunks, and possibly *zero* → enables the graceful "no info" path. | If the corpus is sparse, you may get nothing back even for answerable questions. |
| **Chunk 1000 / overlap 200** | Good general-purpose default for mixed documents. | Dense academic text wants smaller (800/150); long narrative wants larger (1200/250). It's a knob, not a law. |
| **LLM-as-judge (not RAGAS / human eval)** | No ground-truth dataset needed; works on any answer immediately; cheap and automatable. | The judge is itself an LLM — it can be wrong or biased. Best used for *relative* comparison and trend monitoring. |
| **Single static HTML frontend** | One command to run the whole app; no Node toolchain. | Not componentized; wouldn't scale to a large UI; no state management. |
| **Synchronous LLM calls** | Simple, readable code. | Blocks the worker during the call; eval mode (6 calls) is slow. Would use async/streaming in prod. |
| **CORS `allow_origins=["*"]`** | Frictionless local dev. | Insecure for production — must be locked to known origins. |

---

## 11. Known Limitations & How You'd Fix Them

Being able to critique your own project is a strong signal. Each of these is also
a "future work" item in the README.

| Limitation | Fix |
|---|---|
| **No streaming** — user waits for the full answer | Add a Server-Sent Events (SSE) endpoint; stream tokens as they generate |
| **Pure semantic search** — misses exact keyword/ID matches | **Hybrid search**: combine BM25 (keyword) with vector search, then re-rank |
| **No re-ranking** — Top-K by raw similarity only | Add a cross-encoder re-ranker (e.g. Cohere Rerank) after initial retrieval |
| **No metadata filtering at query time** — can't scope to one doc | Pass a `where` filter into the retriever (ChromaDB supports it) |
| **No auth / multi-tenancy** — all docs in one shared collection | API keys + per-user collections |
| **Eval is slow & costly** (6 calls/question) | Sample eval (e.g. 5% of traffic); use a smaller/cheaper judge model; run async |
| **Synchronous & single-worker** | `async` LLM clients; multiple Uvicorn workers; a task queue for ingestion |
| **Only handles text PDFs** — scanned/image PDFs yield nothing | Add OCR (Tesseract) fallback; use a vision model for image-heavy pages |
| **Edited document leaves stale chunks** | On re-upload of a changed file, detect via hash mismatch and delete old `doc_id` chunks first |
| **No tests** | Unit tests for chunking/dedup; the `batch_evaluate` path is the seed of an integration test suite |
| **Not containerized** | A `Dockerfile` + `docker-compose.yml` for one-command deploy |

---

## 12. Interview Q&A

### Conceptual

**Q: What is RAG and why use it?**
A: Retrieval-Augmented Generation. Instead of relying on an LLM's training-time
knowledge, you retrieve relevant documents at query time and put them in the
prompt. It solves knowledge cutoff, lets the model use private data, and sharply
reduces hallucination — all without retraining the model.

**Q: RAG vs. fine-tuning?**
A: Fine-tuning bakes knowledge into weights — expensive, slow, must be redone as
data changes, and the model can still hallucinate. RAG keeps the model frozen and
feeds it facts at runtime — cheap, instantly updatable, and citable. Use
fine-tuning to change *behavior/style/format*; use RAG to change *knowledge*.

**Q: What's an embedding?**
A: A vector that captures the *meaning* of text. Semantically similar texts get
vectors that are close together, which is what makes meaning-based (semantic)
search possible.

**Q: Why chunk documents? How did you pick the size?**
A: A whole document is too large to embed meaningfully and won't fit input
limits; one vector for 50 pages loses all precision. I chunk to ~1000 chars with
200-char overlap. The overlap prevents ideas on a boundary from being split and
lost. 1000/200 is a balanced default — I'd tune smaller for dense technical text,
larger for narrative text.

**Q: Why does the overlap matter?**
A: Without it, a key sentence straddling two chunks gets cut in half — neither
chunk contains the complete idea, so retrieval can't surface it properly. Overlap
guarantees each idea appears whole in at least one chunk.

**Q: Why must ingestion and query use the same embedding model?**
A: Different models produce vectors in different, incomparable spaces. Cosine
similarity between an OpenAI doc vector and a Gemini query vector is meaningless.
They must share an embedding space.

**Q: How does the vector DB find nearest neighbors fast?**
A: Brute force is O(n) over all vectors. ChromaDB uses an HNSW index — a
navigable graph structure that gives approximate nearest neighbors in roughly
logarithmic time. "Approximate" is the trade-off: tiny accuracy loss for huge
speed gains.

**Q: What is cosine similarity?**
A: A measure of the angle between two vectors. It ignores magnitude and captures
directional alignment — for embeddings, direction encodes meaning, so a smaller
angle (cosine closer to 1) means more similar meaning.

### About this project

**Q: Walk me through what happens when a user uploads a PDF.**
A: `/upload` saves the file, then `ingest_pdf()` runs: hash the content for a
`doc_id`, check ChromaDB for a duplicate (skip if found), parse text page-by-page
with pdfplumber keeping page numbers, split into overlapping chunks, embed each
chunk, and store chunks+vectors+metadata in ChromaDB on disk.

**Q: Walk me through a chat request.**
A: `/chat` calls `query()`: embed the question, retrieve Top-5 chunks above
similarity 0.3 from ChromaDB, format them into a numbered context block, build a
prompt (system instructions + context + recent chat history + question), call the
LLM, then build a deduplicated citation list. If eval mode is on, the answer goes
through four judge-LLM calls for scoring.

**Q: How do you prevent hallucination?**
A: Three layers. (1) The system prompt explicitly says "answer only from context,
never add outside info, say so if context is insufficient." (2) A similarity
threshold filters out irrelevant chunks before they reach the prompt. (3) If
retrieval returns nothing, I short-circuit and return a fixed "couldn't find
relevant info" message — no LLM call, so no opportunity to invent an answer.
(4) The faithfulness eval metric catches whatever still slips through.

**Q: How do you handle citations?**
A: pdfplumber preserves the page number in each `Document`'s metadata through
chunking. After generation, I build a source list from the retrieved chunks'
metadata — filename, page, similarity score, and a text excerpt — deduplicated by
(file, page). The frontend renders them as tags under the answer.

**Q: How does follow-up / conversational context work?**
A: The frontend keeps a client-side `chatHistory` and sends the last 6 messages
with each request. `query()` replays the last 3 turns into the prompt before the
new question, so the model can resolve references like "the second one."

**Q: How do you evaluate answer quality?**
A: LLM-as-judge. A second LLM, with rubric prompts at temperature 0, scores each
answer 0–10 on faithfulness, relevancy, context precision, and completeness. Those
combine into a weighted composite and a letter grade. The metrics deliberately
separate retrieval quality from generation quality so I know which stage to fix.

**Q: Why is faithfulness weighted highest (35%)?**
A: Because the worst failure mode of a RAG system is a confident, fluent, *wrong*
answer. A grounded answer that's slightly incomplete is far safer than a polished
hallucination, so faithfulness gets the most weight.

**Q: How would you scale this to millions of documents?**
A: Swap embedded ChromaDB for a hosted/distributed vector DB (Pinecone,
Weaviate, pgvector). Move ingestion to an async task queue. Add multiple Uvicorn
workers behind a load balancer. Batch the embedding calls. Add caching for
repeated queries. Add metadata filtering and per-tenant collections.

**Q: What would you improve if you had another week?**
A: Streaming responses via SSE, hybrid search (BM25 + semantic) with a
cross-encoder re-ranker, metadata filtering to scope queries to a document, async
LLM calls, and a real test suite — `batch_evaluate` is already the foundation for
RAG regression tests.

**Q: How do you swap LLM providers?**
A: One env var: `LLM_PROVIDER=openai` or `gemini`. Both `ingest.py` and `rag.py`
have factory functions (`get_llm()`, `get_embeddings()`) that branch on it. It's
the Factory pattern — the rest of the code is provider-agnostic.

**Q: What does the score threshold do, and what if you set it wrong?**
A: It's the minimum cosine similarity for a chunk to be included. Too low → noisy,
irrelevant chunks pollute the prompt and invite hallucination. Too high → valid
answers get rejected as "no info found." It needs tuning against a representative
query set for each corpus.

**Q: Why FastAPI?**
A: Async support, Pydantic-based request/response validation for free,
auto-generated Swagger docs at `/docs`, and it's the modern Python API standard.
Pydantic catching bad input at the boundary keeps the business logic clean.

---

## 13. Glossary

| Term | Meaning |
|---|---|
| **RAG** | Retrieval-Augmented Generation — retrieve relevant docs, put them in the prompt, let the LLM answer from them |
| **LLM** | Large Language Model (GPT-4o, Gemini, etc.) |
| **Embedding** | A numeric vector representing the meaning of text |
| **Vector database** | A DB that stores embeddings and does fast nearest-neighbor search (here: ChromaDB) |
| **Chunk** | A small slice of a document (~1000 chars here) that gets embedded individually |
| **Chunk overlap** | Shared text between consecutive chunks so boundary ideas aren't lost |
| **Top-K** | The number of most-similar chunks retrieved per query (here: 5) |
| **Cosine similarity** | Angle-based measure of how similar two vectors are |
| **HNSW** | Hierarchical Navigable Small World — the graph index ChromaDB uses for fast approximate nearest-neighbor search |
| **ANN** | Approximate Nearest Neighbor — trades a little accuracy for big speed gains in vector search |
| **Semantic search** | Searching by meaning (via embeddings) rather than keywords |
| **Grounding** | Constraining the LLM to answer only from provided context |
| **Hallucination** | When an LLM confidently states something false/unsupported |
| **LLM-as-judge** | Using a second LLM call with a rubric to score the quality of an answer |
| **Faithfulness** | Whether an answer is supported by the retrieved context |
| **Context precision** | Whether the retrieved chunks were actually relevant — a measure of *retrieval* quality |
| **Temperature** | LLM randomness knob; low = consistent/factual, high = creative/varied |
| **Idempotent** | An operation that has the same effect whether done once or many times (here: re-uploading a file) |
| **CORS** | Cross-Origin Resource Sharing — browser security rules for cross-origin requests |
| **ASGI** | Asynchronous Server Gateway Interface — the async Python web standard Uvicorn implements |
| **Factory pattern** | A function that returns one of several implementations based on config (here: OpenAI vs Gemini) |

---

*Generated as an interview-prep companion to the DocMind RAG chatbot codebase.*
*Read it top to bottom once, then use Section 12 as a drill.*
