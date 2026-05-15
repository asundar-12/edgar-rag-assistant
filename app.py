from fastapi import FastAPI
from main import search, get_answer, load_index, filter_chunks, embed_texts, build_faiss_index, build_context, generate_prompt
from pydantic import BaseModel
import ollama

app = FastAPI()

index, all_chunks = load_index()


class QueryRequest(BaseModel):
    question: str
    company: str | None = None
    speaker: str | None = None

@app.get("/")
def home():
    return {"message": "SEC RAG API running"}


@app.post("/query")
def query_rag(query: str):
    results = search(
        query,
        all_chunks,
        index
    )
    answer = get_answer(query, results)

    print("\n--- Final Answer ---\n")

    print(answer)

def get_answer_stream(question, chunks):

    context = build_context(chunks)

    prompt = generate_prompt(question, context)

    stream = ollama.chat(
        model="mistral",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        stream=True
    )

    for chunk in stream:
        yield chunk["message"]["content"]
        
@app.post("/query_filtered")
def query_filtered(request: QueryRequest):

    filtered_chunks = filter_chunks(
        all_chunks,
        company=request.company,
        speaker=request.speaker
    )

    texts = [c["text"] for c in filtered_chunks]

    embeddings = embed_texts(texts)

    temp_index = build_faiss_index(embeddings)

    results = search(
        request.question,
        filtered_chunks,
        temp_index
    )

    answer = get_answer(
        request.question,
        results
    )

    return {
        "question": request.question,
        "company_filter": request.company,
        "speaker_filter": request.speaker,
        "answer": answer,
        "sources": results
    }