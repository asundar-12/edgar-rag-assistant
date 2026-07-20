from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel

load_dotenv(Path(__file__).resolve().parent / ".env")

from retrieval import filter_chunks, get_bm25, hybrid_retrieve
from generation import try_get_answer
from knowledge_base import KnowledgeBase
from agent import run_agent

app = FastAPI()

# Single shared corpus for both endpoints. The agent mutates this in place when
# it ingests a filing, so /query sees new filings immediately -- reading frozen
# module globals here would let the two endpoints drift apart after an ingest.
kb = KnowledgeBase.load()
if kb.index is not None:
    get_bm25(kb.chunks)


class QueryRequest(BaseModel):
    question: str
    k: int = 8
    no_llm: bool = False
    company: str | None = None
    speaker: str | None = None
    year: str | None = None
    filing_type: str | None = None
    source_contains: str | None = None


@app.get("/")
def home():
    return {"message": "SEC RAG API running"}


@app.post("/query")
def query_rag(request: QueryRequest):
    filtered_chunks = filter_chunks(
        kb.chunks,
        company=request.company,
        speaker=request.speaker,
        year=request.year,
        filing_type=request.filing_type,
        source_contains=request.source_contains,
    )

    if len(filtered_chunks) == 0:
        return {
            "question": request.question,
            "answer": "No chunks match current metadata filters.",
            "filters": {
                "company": request.company,
                "speaker": request.speaker,
                "year": request.year,
                "filing_type": request.filing_type,
                "source_contains": request.source_contains,
            },
            "sources": [],
        }

    # Restrict the prebuilt index to the filtered subset instead of re-embedding it.
    allowed_ids = {c["chunk_id"] for c in filtered_chunks}
    if len(allowed_ids) == len(kb.chunks):
        allowed_ids = None

    results = hybrid_retrieve(
        query=request.question,
        chunks=kb.chunks,
        index=kb.index,
        k=request.k,
        allowed_ids=allowed_ids,
    )

    if request.no_llm:
        answer = "Skipped LLM generation (no_llm=true)."
    else:
        answer = try_get_answer(request.question, results)

    return {
        "question": request.question,
        "answer": answer,
        "filters": {
            "company": request.company,
            "speaker": request.speaker,
            "year": request.year,
            "filing_type": request.filing_type,
            "source_contains": request.source_contains,
        },
        "retrieved_count": len(results),
        "sources": results,
    }


class AgentRequest(BaseModel):
    question: str


@app.get("/filings")
def list_filings():
    """What the agent has ingested so far, for visibility into the corpus."""
    return {"corpus_size": len(kb.chunks), "filings": kb.companies()}


@app.post("/agent/query")
def agent_query(request: AgentRequest):
    """Answer a question, letting the agent acquire the filing on demand.

    Unlike /query, this can grow the corpus: a question about an unindexed
    company triggers an EDGAR search and ingest before retrieval. kb is shared,
    so anything ingested here is immediately visible to /query too.
    """
    result = run_agent(request.question, kb)
    return {
        "question": request.question,
        "answer": result["answer"],
        "citations_valid": result.get("citations_valid"),
        "trace": result.get("trace", []),
    }
