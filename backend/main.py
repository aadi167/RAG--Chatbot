"""
main.py — FastAPI server + serves the frontend UI
Open http://localhost:8000 in your browser — no separate frontend step needed.
"""

import os
import logging
from pathlib import Path
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from ingest import ingest_pdf, list_documents, delete_document
from rag import query
from evaluator import evaluate, batch_evaluate

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR    = Path(__file__).resolve().parent.parent
UPLOAD_DIR  = Path(os.getenv("UPLOAD_DIR", str(BASE_DIR / "data" / "uploads")))
FRONTEND_DIR = BASE_DIR / "frontend"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# ─── App ─────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="RAG Chatbot API",
    description="Document Q&A with LangChain + ChromaDB + OpenAI/Gemini",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend/index.html at root
@app.get("/", include_in_schema=False)
async def serve_ui():
    return FileResponse(str(FRONTEND_DIR / "index.html"))

# Serve any other static files in frontend/ (css, js, images if added later)
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# ─── Models ──────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question:     str  = Field(..., min_length=1, max_length=2000)
    eval_mode:    bool = Field(False)
    chat_history: Optional[List[Dict[str, str]]] = Field(None)

class ChatResponse(BaseModel):
    answer:  str
    sources: List[Dict[str, Any]]
    model:   str
    eval:    Optional[Dict[str, Any]] = None

class BatchEvalRequest(BaseModel):
    test_cases: List[Dict[str, Any]]


# ─── API Endpoints ────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status":     "ok",
        "provider":   os.getenv("LLM_PROVIDER", "openai"),
        "model":      os.getenv("LLM_MODEL", "gpt-4o-mini"),
        "eval":       os.getenv("EVAL_ENABLED", "true"),
        "upload_dir": str(UPLOAD_DIR),
    }


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")

    dest = UPLOAD_DIR / file.filename
    try:
        content = await file.read()
        if len(content) == 0:
            raise HTTPException(400, "Uploaded file is empty.")
        dest.write_bytes(content)
        logger.info(f"Saved: {dest} ({len(content)} bytes)")
        result = ingest_pdf(str(dest))
        return JSONResponse(content=result)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload error: {e}", exc_info=True)
        dest.unlink(missing_ok=True)
        raise HTTPException(500, f"Ingestion failed: {str(e)}")


@app.get("/documents")
async def get_documents():
    try:
        docs = list_documents()
        return {"documents": docs, "count": len(docs)}
    except Exception as e:
        raise HTTPException(500, str(e))


@app.delete("/documents/{doc_id}")
async def remove_document(doc_id: str):
    try:
        result = delete_document(doc_id)
        if result["status"] == "not_found":
            raise HTTPException(404, f"Document '{doc_id}' not found.")
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    try:
        result = query(req.question, chat_history=req.chat_history)
        eval_result = None
        if req.eval_mode and result.get("chunks"):
            eval_result = evaluate(
                question=req.question,
                answer=result["answer"],
                chunks=result["chunks"],
            )
        return ChatResponse(
            answer=result["answer"],
            sources=result["sources"],
            model=result["model"],
            eval=eval_result,
        )
    except Exception as e:
        logger.error(f"Chat error: {e}", exc_info=True)
        raise HTTPException(500, f"Query failed: {str(e)}")


@app.post("/eval/batch")
async def batch_eval(req: BatchEvalRequest):
    try:
        return batch_evaluate(req.test_cases)
    except Exception as e:
        raise HTTPException(500, str(e))


# ─── Run ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))
    print(f"\nDocMind is running on http://{host}:{port}\n")
    uvicorn.run("main:app", host=host, port=port)

