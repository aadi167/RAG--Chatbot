"""
rag.py — Retrieval-Augmented Generation chain
  1. Embed the query
  2. Retrieve top-K relevant chunks from ChromaDB
  3. Build a grounded prompt
  4. Generate answer via OpenAI / Gemini
  5. Return answer + source citations
"""

import os
import logging
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from ingest import get_vector_store

load_dotenv()
logger = logging.getLogger(__name__)

# ─── Config ──────────────────────────────────────────────────────────────────

LLM_PROVIDER    = os.getenv("LLM_PROVIDER", "openai").lower()
LLM_MODEL       = os.getenv("LLM_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
TOP_K           = int(os.getenv("TOP_K", 5))
SCORE_THRESHOLD = float(os.getenv("SCORE_THRESHOLD", 0.3))

# ─── System prompt ───────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a precise document analyst. Answer questions ONLY using the provided context.

Rules:
- Be concise and factual
- Cite specific page numbers when possible (e.g. "[p.3]")
- If the context doesn't contain enough information, say so clearly
- Never hallucinate or add information not present in the context
- Structure long answers with bullet points or numbered lists

Context:
{context}
"""

# ─── LLM factory ─────────────────────────────────────────────────────────────

def get_llm():
    if LLM_PROVIDER == "gemini":
        return ChatGoogleGenerativeAI(
            model=LLM_MODEL or "gemini-1.5-flash",
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=0.1,
        )
    return ChatOpenAI(
        model=LLM_MODEL or "gpt-4o-mini",
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0.1,
    )


def get_embeddings():
    if LLM_PROVIDER == "gemini":
        return GoogleGenerativeAIEmbeddings(
            model=EMBEDDING_MODEL or "models/text-embedding-004",
            google_api_key=os.getenv("GOOGLE_API_KEY"),
        )
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
    )


# ─── Retriever ───────────────────────────────────────────────────────────────

def get_retriever():
    embeddings   = get_embeddings()
    vector_store = get_vector_store(embeddings)
    return vector_store.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": TOP_K, "score_threshold": SCORE_THRESHOLD},
    )


def format_context(docs: List[Document]) -> str:
    """Format retrieved chunks into a numbered context block."""
    parts = []
    for i, doc in enumerate(docs, start=1):
        meta   = doc.metadata
        source = meta.get("source", "unknown")
        page   = meta.get("page", "?")
        parts.append(
            f"[{i}] Source: {source}, Page {page}\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(parts)


# ─── RAG chain ───────────────────────────────────────────────────────────────

def build_rag_chain():
    retriever = get_retriever()
    llm       = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])

    def retrieve_and_format(inputs):
        docs     = retriever.invoke(inputs["question"])
        context  = format_context(docs)
        return {"context": context, "question": inputs["question"], "docs": docs}

    # We build a simple pipeline that also returns docs for eval
    return retrieve_and_format, prompt, llm


def query(question: str, chat_history: Optional[List[Dict]] = None) -> Dict[str, Any]:
    """
    Full RAG query.
    Returns: answer, sources, retrieved_chunks (for eval).
    """
    retrieve_fn, prompt, llm = build_rag_chain()

    # 1. Retrieve
    data    = retrieve_fn({"question": question})
    docs    = data["docs"]
    context = data["context"]

    if not docs:
        return {
            "answer":  "I couldn't find relevant information in the uploaded documents to answer this question.",
            "sources": [],
            "chunks":  [],
            "model":   LLM_MODEL,
        }

    # 2. Build messages with optional chat history
    messages = [("system", SYSTEM_PROMPT.format(context=context))]
    if chat_history:
        for turn in chat_history[-6:]:  # Last 3 turns
            messages.append(("human",     turn["human"]))
            messages.append(("assistant", turn["assistant"]))
    messages.append(("human", question))

    prompt_value = ChatPromptTemplate.from_messages(messages)
    chain        = prompt_value | llm | StrOutputParser()
    answer       = chain.invoke({})

    # 3. Build source list
    sources = []
    seen    = set()
    for doc in docs:
        key = (doc.metadata.get("source"), doc.metadata.get("page"))
        if key not in seen:
            seen.add(key)
            sources.append({
                "source": doc.metadata.get("source", "unknown"),
                "page":   doc.metadata.get("page", "?"),
                "score":  round(doc.metadata.get("score", 0.0), 3),
                "excerpt": doc.page_content[:200] + "...",
            })

    return {
        "answer":  answer,
        "sources": sources,
        "chunks":  [doc.page_content for doc in docs],
        "model":   LLM_MODEL,
    }
