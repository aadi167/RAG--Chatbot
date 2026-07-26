"""
evaluator.py — Answer quality evaluation layer
Scores each RAG response on 4 dimensions:

  1. Faithfulness       — Is the answer grounded in the retrieved context?
  2. Answer Relevancy   — Does the answer address the actual question?
  3. Context Precision  — Are the retrieved chunks actually useful?
  4. Completeness       — Does the answer cover all aspects of the question?

Uses a lightweight LLM-as-judge approach (no external eval framework needed),
with optional RAGAS integration when a ground-truth dataset is available.
"""

import os
import json
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
logger = logging.getLogger(__name__)

def get_provider() -> str:
    prov = os.getenv("LLM_PROVIDER")
    if prov:
        return prov.lower()
    if os.getenv("GOOGLE_API_KEY"):
        return "gemini"
    return "openai"

LLM_PROVIDER = get_provider()
LLM_MODEL    = os.getenv("LLM_MODEL", "gemini-2.5-flash" if get_provider() == "gemini" else "gpt-4o-mini")
EVAL_ENABLED = os.getenv("EVAL_ENABLED", "true").lower() == "true"

# ─── Judge LLM ───────────────────────────────────────────────────────────────

def get_judge_llm():
    """Use a capable model as the judge — defaults to same provider."""
    if get_provider() == "gemini":
        return ChatGoogleGenerativeAI(
            model=LLM_MODEL or "gemini-2.5-flash",
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=0,
        )
    return ChatOpenAI(
        model=LLM_MODEL or "gpt-4o-mini",
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0,
    )


# ─── Eval prompts ────────────────────────────────────────────────────────────

FAITHFULNESS_PROMPT = """\
You are an evaluator assessing whether an AI answer is faithful to the provided context.

QUESTION: {question}
CONTEXT: {context}
ANSWER: {answer}

Evaluate faithfulness: Does the answer only use information from the context?
Score 0-10 where:
  10 = Perfectly grounded, no unsupported claims
  7-9 = Mostly grounded, minor inferences
  4-6 = Some claims not supported by context  
  1-3 = Significant hallucinations or unsupported claims
  0   = Answer ignores context entirely

Respond ONLY with valid JSON:
{{"score": <number>, "reasoning": "<1-2 sentences explaining the score>"}}"""

RELEVANCY_PROMPT = """\
You are an evaluator assessing whether an AI answer is relevant to the question asked.

QUESTION: {question}
ANSWER: {answer}

Evaluate answer relevancy: Does the answer directly address what was asked?
Score 0-10 where:
  10 = Perfectly on-point, addresses all aspects
  7-9 = Mostly relevant, minor tangents
  4-6 = Partially relevant, misses key aspects
  1-3 = Mostly irrelevant
  0   = Completely off-topic

Respond ONLY with valid JSON:
{{"score": <number>, "reasoning": "<1-2 sentences explaining the score>"}}"""

CONTEXT_PRECISION_PROMPT = """\
You are an evaluator assessing whether retrieved context chunks are useful for answering a question.

QUESTION: {question}
RETRIEVED CONTEXT CHUNKS:
{context}

Evaluate context precision: Are the retrieved chunks actually relevant and useful for answering this question?
Score 0-10 where:
  10 = All chunks are highly relevant
  7-9 = Most chunks relevant, 1-2 off-topic
  4-6 = Mixed relevance
  1-3 = Mostly irrelevant chunks
  0   = No relevant chunks retrieved

Respond ONLY with valid JSON:
{{"score": <number>, "reasoning": "<1-2 sentences explaining the score>"}}"""

COMPLETENESS_PROMPT = """\
You are an evaluator assessing whether an AI answer is complete.

QUESTION: {question}
CONTEXT: {context}
ANSWER: {answer}

Evaluate completeness: Given the available context, does the answer cover all important aspects?
Score 0-10 where:
  10 = Comprehensive coverage of all relevant information
  7-9 = Good coverage, minor gaps
  4-6 = Covers main points but misses supporting details
  1-3 = Superficial coverage
  0   = Extremely incomplete

Respond ONLY with valid JSON:
{{"score": <number>, "reasoning": "<1-2 sentences explaining the score>"}}"""


# ─── Core eval functions ─────────────────────────────────────────────────────

def _run_eval(prompt_template: str, variables: Dict) -> Dict[str, Any]:
    """Run a single LLM-as-judge evaluation."""
    try:
        llm    = get_judge_llm()
        prompt = ChatPromptTemplate.from_template(prompt_template)
        chain  = prompt | llm | StrOutputParser()
        raw    = chain.invoke(variables)

        # Strip markdown fences if present
        clean = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        return json.loads(clean)
    except json.JSONDecodeError:
        logger.warning(f"Could not parse eval JSON: {raw}")
        return {"score": 0, "reasoning": "Evaluation parsing failed"}
    except Exception as e:
        logger.error(f"Eval error: {e}")
        return {"score": 0, "reasoning": f"Evaluation error: {str(e)}"}


def evaluate(
    question: str,
    answer: str,
    chunks: List[str],
    *,
    ground_truth: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Score a RAG answer on 4 dimensions.
    Returns a structured eval report.
    """
    if not EVAL_ENABLED:
        return {"enabled": False}

    context = "\n\n---\n\n".join(
        f"[Chunk {i+1}]: {chunk[:500]}" for i, chunk in enumerate(chunks)
    )

    # Run all 4 evaluations
    faithfulness = _run_eval(FAITHFULNESS_PROMPT, {
        "question": question, "context": context, "answer": answer
    })
    relevancy = _run_eval(RELEVANCY_PROMPT, {
        "question": question, "answer": answer
    })
    precision = _run_eval(CONTEXT_PRECISION_PROMPT, {
        "question": question, "context": context
    })
    completeness = _run_eval(COMPLETENESS_PROMPT, {
        "question": question, "context": context, "answer": answer
    })

    scores = {
        "faithfulness":      faithfulness.get("score", 0),
        "answer_relevancy":  relevancy.get("score", 0),
        "context_precision": precision.get("score", 0),
        "completeness":      completeness.get("score", 0),
    }

    # Weighted composite score
    weights = {
        "faithfulness":      0.35,
        "answer_relevancy":  0.30,
        "context_precision": 0.20,
        "completeness":      0.15,
    }
    composite = sum(scores[k] * weights[k] for k in scores)

    return {
        "enabled":   True,
        "timestamp": datetime.utcnow().isoformat(),
        "composite": round(composite, 2),
        "grade":     _grade(composite),
        "scores":    scores,
        "reasoning": {
            "faithfulness":      faithfulness.get("reasoning", ""),
            "answer_relevancy":  relevancy.get("reasoning", ""),
            "context_precision": precision.get("reasoning", ""),
            "completeness":      completeness.get("reasoning", ""),
        },
        "weights": weights,
    }


def _grade(score: float) -> str:
    if score >= 8.5: return "A"
    if score >= 7.5: return "B"
    if score >= 6.0: return "C"
    if score >= 4.0: return "D"
    return "F"


# ─── Batch eval (for test sets) ──────────────────────────────────────────────

def batch_evaluate(test_cases: List[Dict]) -> Dict[str, Any]:
    """
    Evaluate a batch of QA pairs.
    
    test_cases: [{"question": ..., "answer": ..., "chunks": [...], "ground_truth": ...}]
    Returns aggregated metrics.
    """
    results = []
    for case in test_cases:
        result = evaluate(
            question     = case["question"],
            answer       = case["answer"],
            chunks       = case.get("chunks", []),
            ground_truth = case.get("ground_truth"),
        )
        result["question"] = case["question"]
        results.append(result)

    # Aggregate
    metric_keys = ["faithfulness", "answer_relevancy", "context_precision", "completeness"]
    agg = {k: round(sum(r["scores"][k] for r in results) / len(results), 2) for k in metric_keys}

    return {
        "n":             len(results),
        "avg_composite": round(sum(r["composite"] for r in results) / len(results), 2),
        "avg_scores":    agg,
        "results":       results,
    }
