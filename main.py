import re
import time
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from bs4 import BeautifulSoup
import ollama
from dotenv import load_dotenv
import os
import pickle
load_dotenv(".env")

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

def filter_chunks(chunks, company=None, speaker=None):

    filtered = chunks

    if company:
        filtered = [
            c for c in filtered
            if c["company"].lower() == company.lower()
        ]

    if speaker:
        filtered = [
            c for c in filtered
            if speaker.lower() in c["speaker"].lower()
        ]

    return filtered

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

def save_index(index, chunks):

    faiss.write_index(index, "faiss.index")

    with open("chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

def load_index():

    index = faiss.read_index("faiss.index")

    with open("chunks.pkl", "rb") as f:
        chunks = pickle.load(f)

    return index, chunks

def search(query, chunks, index, k=2):

    q_embed = embed_texts([query])[0]

    _, indices = index.search(
        np.array([q_embed], dtype=np.float32),
        k
    )

    return [chunks[i] for i in indices[0]]


if __name__ == "__main__":
    files = [
        "data/appleQ1.html",
        "data/microsoftQ1.html"
    ]
    
    all_chunks = []

    for filepath in files:
        paragraphs, source_file = parse_html(filepath)

        chunks = chunk_texts(paragraphs, filepath)

        all_chunks.extend(chunks)
    
    if os.path.exists("faiss.index"):

        print("Loading existing FAISS index...")

        index, all_chunks = load_index()

    else:

        print("Building new FAISS index...")

        texts = [c["text"] for c in all_chunks]

        embeddings = embed_texts(texts)

        index = build_faiss_index(embeddings)

        save_index(index, all_chunks)
    # all_chunks = filter_chunks(all_chunks, company="Microsoft")

    query = "Compare cloud strategy between Apple and Microsoft?"

    results = search(
        query,
        all_chunks,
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
    
    