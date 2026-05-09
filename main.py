import re
import time
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from bs4 import BeautifulSoup
import ollama
SPEAKER_RE = re.compile(r'^([A-Z][A-Z\s\.]{1,40}):$')

model = SentenceTransformer("all-MiniLM-L6-v2")


def build_context(chunks):
    return "\n\n".join(
        [
            f"[Speaker: {c['speaker']}] {c['text']}"
            for c in chunks
        ]
    )


def generate_prompt(question, context):

    return f"""
You are a financial analyst.

Answer the question using ONLY the context below.

If the answer is not in the context, say "Not found in earnings call."

---

Context:
{context}

---

Question:
{question}

---

Answer:
"""


def embed_texts(texts):
    return model.encode(texts).astype("float32")


def get_answer(question, chunks):

    context = build_context(chunks)

    prompt = generate_prompt(question, context)

    start = time.time()

    response = ollama.chat(
        model="mistral",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    end = time.time()

    print(f"\nResponse time: {end - start:.2f} seconds\n")

    return response["message"]["content"]


def parse_html(filepath):

    with open(filepath, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "html.parser")

    paragraphs = []
    current_speaker = "Unknown"

    for p in soup.find_all("p"):
        text = p.get_text(strip=True)
        if not text:
            continue

        if SPEAKER_RE.match(text) and len(text.split()) <= 5:
            current_speaker = text.rstrip(":")
            continue

        paragraphs.append({"text": text, "speaker": current_speaker})

    return paragraphs, filepath


def chunk_texts(paragraphs, filepath, chunk_size=5, overlap=1):

    chunks = []

    step = chunk_size - overlap

    for i in range(0, len(paragraphs), step):

        chunk_paras = paragraphs[i:i + chunk_size]
        text = " ".join(p["text"] for p in chunk_paras)
        speaker = chunk_paras[0]["speaker"] if chunk_paras else "Unknown"

        if text:
            chunks.append({
                "text": text,
                "chunk_id": len(chunks),
                "source": filepath,
                "company": "Microsoft",
                "quarter": "Q3 2026",
                "speaker": speaker
            })

    return chunks


def build_faiss_index(embeddings):

    dim = len(embeddings[0])

    index = faiss.IndexFlatL2(dim)

    index.add(np.array(embeddings, dtype=np.float32))

    return index


def search(query, chunks, index, k=2):

    q_embed = embed_texts([query])[0]

    _, indices = index.search(
        np.array([q_embed], dtype=np.float32),
        k
    )

    return [chunks[i] for i in indices[0]]


if __name__ == "__main__":

    filepath = "data/microsoftQ1.html"

    paragraphs, source_file = parse_html(filepath)

    chunks = chunk_texts(paragraphs, filepath)

    texts = [c["text"] for c in chunks]

    embeddings = embed_texts(texts)

    index = build_faiss_index(embeddings)

    query = "What products contributed the to revenue growth?"

    results = search(
        query,
        chunks,
        index
    )

    print("\n--- Retrieved Chunks ---\n")

    for r in results:
        print(f"Chunk ID: {r['chunk_id']}")
        print(f"Speaker: {r['speaker']}")
        print(f"Text: {r['text'][:300]}")
        print()

    answer = get_answer(query, results)

    print("\n--- Final Answer ---\n")

    print(answer)