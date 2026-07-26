"""
ingest.py — PDF ingestion pipeline
  1. Parse PDF (text + metadata)
  2. Chunk with overlap
  3. Embed with OpenAI / Gemini
  4. Persist to ChromaDB
"""

import os
import hashlib
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

import pdfplumber
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.embeddings import Embeddings
import google.generativeai as genai

load_dotenv()
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent

# ─── Config ──────────────────────────────────────────────────────────────────

CHUNK_SIZE       = int(os.getenv("CHUNK_SIZE", 1000))
CHUNK_OVERLAP    = int(os.getenv("CHUNK_OVERLAP", 200))
chroma_env        = os.getenv("CHROMA_PERSIST_DIR", str(BASE_DIR / "data" / "chroma_db"))
CHROMA_DIR       = str((BASE_DIR / chroma_env).resolve() if not Path(chroma_env).is_absolute() else Path(chroma_env))
COLLECTION_NAME  = os.getenv("CHROMA_COLLECTION", "rag_documents")
def get_provider() -> str:
    prov = os.getenv("LLM_PROVIDER")
    if prov:
        return prov.lower()
    if os.getenv("GOOGLE_API_KEY"):
        return "gemini"
    return "openai"

LLM_PROVIDER    = get_provider()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")


# ─── Embeddings factory ───────────────────────────────────────────────────────

class GeminiEmbeddings(Embeddings):
    def __init__(self, model: str = "models/gemini-embedding-001", api_key: Optional[str] = None):
        self.model = model
        api_key = api_key or os.getenv("GOOGLE_API_KEY")
        if api_key:
            genai.configure(api_key=api_key)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        res = genai.embed_content(model=self.model, content=texts)
        emb = res.get("embedding", [])
        if emb and isinstance(emb[0], float):
            return [emb]
        return emb

    def embed_query(self, text: str) -> List[float]:
        res = genai.embed_content(model=self.model, content=text)
        emb = res.get("embedding", [])
        if emb and isinstance(emb[0], list):
            return emb[0]
        return emb


def get_embeddings():
    if get_provider() == "gemini":
        return GeminiEmbeddings(
            model=EMBEDDING_MODEL or "models/gemini-embedding-001",
            api_key=os.getenv("GOOGLE_API_KEY"),
        )
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
    )


# ─── PDF parsing ─────────────────────────────────────────────────────────────

def parse_pdf(file_path: str) -> List[Document]:
    """Extract text from each page, preserving page-level metadata."""
    docs = []
    path = Path(file_path)

    with pdfplumber.open(file_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            text = text.strip()
            if not text:
                continue

            docs.append(Document(
                page_content=text,
                metadata={
                    "source":    path.name,
                    "file_path": str(path),
                    "page":      page_num,
                    "total_pages": len(pdf.pages),
                    "doc_id":    _file_hash(file_path),
                }
            ))

    logger.info(f"Parsed {len(docs)} pages from '{path.name}'")
    return docs


def _file_hash(file_path: str) -> str:
    """Stable SHA256 hash of file content (used to detect duplicates)."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


# ─── Chunking ────────────────────────────────────────────────────────────────

def chunk_documents(docs: List[Document]) -> List[Document]:
    """Split page-level docs into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(docs)

    # Add chunk index to metadata
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
        chunk.metadata["chunk_total"] = len(chunks)

    logger.info(f"Created {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks


# ─── Vector store ────────────────────────────────────────────────────────────

def get_vector_store(embeddings=None) -> Chroma:
    if embeddings is None:
        embeddings = get_embeddings()
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )


def ingest_pdf(file_path: str) -> Dict[str, Any]:
    """
    Full pipeline: parse → chunk → embed → store.
    Returns a summary dict.
    """
    embeddings   = get_embeddings()
    vector_store = get_vector_store(embeddings)

    # Check if already ingested (by doc_id)
    doc_id = _file_hash(file_path)
    existing = vector_store.get(where={"doc_id": doc_id})
    if existing and existing.get("ids"):
        msg = f"Document '{Path(file_path).name}' already indexed ({len(existing['ids'])} chunks). Skipping."
        logger.info(msg)
        return {"status": "skipped", "message": msg, "chunks": len(existing["ids"])}

    # Pipeline
    pages  = parse_pdf(file_path)
    chunks = chunk_documents(pages)

    # Upsert into ChromaDB
    vector_store.add_documents(chunks)

    summary = {
        "status":   "success",
        "file":     Path(file_path).name,
        "pages":    len(pages),
        "chunks":   len(chunks),
        "doc_id":   doc_id,
        "provider": LLM_PROVIDER,
        "model":    EMBEDDING_MODEL,
    }
    logger.info(f"Ingested: {summary}")
    return summary


def list_documents() -> List[Dict[str, Any]]:
    """Return unique documents currently in the vector store."""
    store = get_vector_store()
    result = store.get()

    seen = {}
    for meta in (result.get("metadatas") or []):
        doc_id = meta.get("doc_id", "unknown")
        if doc_id not in seen:
            seen[doc_id] = {
                "doc_id":      doc_id,
                "source":      meta.get("source", "unknown"),
                "total_pages": meta.get("total_pages", 0),
            }

    return list(seen.values())


def delete_document(doc_id: str) -> Dict[str, Any]:
    """Remove all chunks belonging to a document from the store."""
    store  = get_vector_store()
    result = store.get(where={"doc_id": doc_id})
    ids    = result.get("ids", [])

    if not ids:
        return {"status": "not_found", "doc_id": doc_id}

    store.delete(ids=ids)
    return {"status": "deleted", "doc_id": doc_id, "chunks_removed": len(ids)}
