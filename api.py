from fastapi import FastAPI
from pydantic import BaseModel

from retrieval import load_index, filter_chunks, embed_texts, build_faiss_index, hybrid_retrieve
from generation import try_get_answer

app = FastAPI()

# Load persisted corpus and index built by CLI indexing flow.
index, all_chunks = load_index()


class QueryRequest(BaseModel):
    question: str
    k: int = 8
    no_llm: bool = False
    company: str | None = None
    speaker: str | None = None
    year: str | None = None
    filing_type: str | None = None
    source_contains: str | None = None
    output_file: str | None = None


@app.get("/")
def home():
    return {"message": "SEC RAG API running"}


@app.post("/query")
def query_rag(request: QueryRequest):
    filtered_chunks = filter_chunks(
        all_chunks,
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

    filtered_embeddings = embed_texts([c["text"] for c in filtered_chunks])
    filtered_index = build_faiss_index(filtered_embeddings)

    results = hybrid_retrieve(
        query=request.question,
        chunks=filtered_chunks,
        index=filtered_index,
        k=request.k,
    )

    if request.no_llm:
        answer = "Skipped LLM generation (--no-llm)."
    else:
        answer = try_get_answer(request.question, results)

    if request.output_file:
        with open(request.output_file, "w") as f:
            f.write(answer)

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
        "output_file": request.output_file,
    }
