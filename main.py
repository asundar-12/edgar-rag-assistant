import re
import time
import argparse
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from bs4 import BeautifulSoup
import ollama
from dotenv import load_dotenv
import os
import pickle
from rank_bm25 import BM25Okapi

load_dotenv(".env")

SPEAKER_RE = re.compile(r'^([A-Z][A-Z\s\.]{1,40}):$')
CHUNK_REF_RE = re.compile(r"\[chunk:\s*(\d+)\]", re.IGNORECASE)
_model = None

def infer_year_from_path(filepath):
    match = re.search(r"(20\d{2})", filepath)
    if match:
        return match.group(1)
    return "Unknown"


def infer_filing_type_from_path(filepath):
    lower = filepath.lower()
    if "10k" in lower or "10-k" in lower:
        return "10-K"
    if "10q" in lower or "10-q" in lower:
        return "10-Q"
    return "Unknown"


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model

def embed_texts(texts):
    return get_model().encode(texts).astype("float32")

# ----------------------------
# BM25
# ----------------------------
def build_bm25_index(chunks):
    corpus = [chunk["text"].lower().split() for chunk in chunks]
    return BM25Okapi(corpus)


def bm25_search(query, chunks, bm25, k=5):
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    top_indices = np.argsort(scores)[::-1][:k]
    return [chunks[i] for i in top_indices]


# ----------------------------
# LLM
# ----------------------------
def build_context(chunks):
    return "\n\n".join(
        f"[Speaker: {c['speaker']}] {c['text']}"
        for c in chunks
    )


def build_cited_context(chunks):
    return "\n\n".join(
        f"[chunk:{c['chunk_id']}] [source:{c['source']}] [speaker:{c['speaker']}] {c['text']}"
        for c in chunks
    )


def generate_prompt(question, context):
    return f"""
You are a financial analyst.

Answer the question using ONLY the context below.

If the answer is not in the context, say "Not found in provided documents."

---

Context:
{context}

---

Question:
{question}

---

Answer:
"""


def generate_citation_prompt(question, context):
    return f"""
You are a financial analyst.

Answer using ONLY the provided context.

Citation rules (must follow):
1) Every factual sentence must end with one or more citations in this exact format: [chunk:ID]
2) Use only chunk IDs that exist in the context.
3) If evidence is missing, say: Not found in provided documents. [chunk:NA]
4) Do not use outside knowledge.

---

Context:
{context}

---

Question:
{question}

---

Answer:
"""


def get_answer(question, chunks):
    context = build_cited_context(chunks)
    prompt = generate_citation_prompt(question, context)

    start = time.time()

    response = ollama.chat(
        model="gemma2:2b",
        messages=[{"role": "user", "content": prompt}]
    )

    end = time.time()
    print(f"\nResponse time: {end - start:.2f} seconds\n")

    return response["message"]["content"]


def extract_citations(answer_text):
    return [int(x) for x in CHUNK_REF_RE.findall(answer_text)]


def validate_citations(answer_text, chunks):
    allowed_ids = {c["chunk_id"] for c in chunks}
    found = extract_citations(answer_text)
    if not found:
        return False, "No citations found in answer."
    bad = [cid for cid in found if cid not in allowed_ids]
    if bad:
        return False, f"Invalid citation IDs: {sorted(set(bad))}"
    return True, None


def try_get_answer(question, chunks):
    try:
        answer = get_answer(question, chunks)
        valid, err = validate_citations(answer, chunks)
        if valid:
            return answer
        return f"Citation validation failed: {err}\n\nRaw answer:\n{answer}"
    except Exception as e:
        return f"LLM generation unavailable: {e}"


# ----------------------------
# HTML PARSER
# ----------------------------
def parse_html(filepath):
    with open(filepath, "r", encoding="latin-1") as f:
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

    # Some SEC 10-K HTML files are heavily inline-tagged and sparse in <p> tags.
    # Fallback to body-level text blocks so ingestion does not silently drop a filing.
    if len(paragraphs) < 50:
        fallback_blocks = []
        for text in soup.stripped_strings:
            cleaned = " ".join(text.split())
            if len(cleaned) < 60:
                continue
            fallback_blocks.append(cleaned)

        unique_blocks = []
        seen = set()
        for block in fallback_blocks:
            if block in seen:
                continue
            seen.add(block)
            unique_blocks.append(block)

        if unique_blocks:
            paragraphs = [{"text": block, "speaker": "Unknown"} for block in unique_blocks]

    return paragraphs, filepath


def infer_company_from_path(filepath):
    lower = filepath.lower()
    if "apple" in lower or "aapl" in lower:
        return "Apple"
    if "microsoft" in lower or "msft" in lower:
        return "Microsoft"
    return "Unknown"

def filter_chunks(
    chunks,
    company=None,
    speaker=None,
    year=None,
    filing_type=None,
    source_contains=None,
):
    filtered = chunks

    if company:
        filtered = [c for c in filtered if c.get("company", "").lower() == company.lower()]

    if speaker:
        filtered = [c for c in filtered if speaker.lower() in c.get("speaker", "").lower()]

    if year:
        filtered = [c for c in filtered if str(c.get("year", "")).lower() == str(year).lower()]

    if filing_type:
        filtered = [c for c in filtered if c.get("filing_type", "").lower() == filing_type.lower()]

    if source_contains:
        filtered = [c for c in filtered if source_contains.lower() in c.get("source", "").lower()]

    return filtered



# ----------------------------
# CHUNKING
# ----------------------------
def chunk_texts(paragraphs, filepath, chunk_size=5, overlap=1, year_fallback=None):
    chunks = []
    step = chunk_size - overlap
    inferred_year = infer_year_from_path(filepath)
    year = inferred_year if inferred_year != "Unknown" else (year_fallback or "Unknown")

    for i in range(0, len(paragraphs), step):
        chunk_paras = paragraphs[i:i + chunk_size]
        text = " ".join(p["text"] for p in chunk_paras)
        speaker = chunk_paras[0]["speaker"] if chunk_paras else "Unknown"

        if text:
            chunks.append({
            "text": text,
            "chunk_id": None,
            "source": filepath,
            "company": infer_company_from_path(filepath),
            "filing_type": infer_filing_type_from_path(filepath),
            "year": year,
            "quarter": "N/A",
            "speaker": speaker
        })

    return chunks


# ----------------------------
# FAISS
# ----------------------------
def build_faiss_index(embeddings):
    dim = len(embeddings[0])
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings, dtype=np.float32))
    return index


def search(query, chunks, index, k=5):
    q_embed = embed_texts([query])[0]
    _, indices = index.search(np.array([q_embed], dtype=np.float32), k)
    return [chunks[i] for i in indices[0]]


def save_index(index, chunks):
    faiss.write_index(index, "faiss.index")
    with open("chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)


def load_index():
    index = faiss.read_index("faiss.index")
    with open("chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    return index, chunks


def assign_global_chunk_ids(chunks):
    for i, chunk in enumerate(chunks):
        chunk["chunk_id"] = i


def build_or_load_index(chunks, force_rebuild=False):
    should_load = os.path.exists("faiss.index") and os.path.exists("chunks.pkl") and not force_rebuild
    if should_load:
        print("Loading existing FAISS index and chunk store...")
        return load_index()

    print("Building new FAISS index...")
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)
    index = build_faiss_index(embeddings)
    save_index(index, chunks)
    return index, chunks


def hybrid_retrieve(query, chunks, index, k=5):
    bm25_index = build_bm25_index(chunks)
    faiss_results = search(query, chunks, index, k=k)
    bm25_results = bm25_search(query, chunks, bm25_index, k=k)

    results = []
    seen = set()
    for r in faiss_results + bm25_results:
        if r["chunk_id"] not in seen:
            results.append(r)
            seen.add(r["chunk_id"])
    return results


def print_retrieval_debug(results):
    print("\n--- Retrieved Chunks ---\n")
    for i, r in enumerate(results, start=1):
        snippet = r["text"][:300].replace("\n", " ")
        print(f"{i}. Chunk ID: {r['chunk_id']}")
        print(f"   Company: {r['company']}")
        print(f"   Source: {r['source']}")
        print(f"   Speaker: {r['speaker']}")
        print(f"   Text: {snippet}")
        print()


# ----------------------------
# MAIN
# ----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SEC RAG ingestion and retrieval pipeline.")
    parser.add_argument("--files", nargs="+", default=["data/appleQ1.html", "data/microsoftQ1.html"])
    parser.add_argument("--query", default="What did each CEO say about emerging markets like India?")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--company", default=None)
    parser.add_argument("--speaker", default=None)
    parser.add_argument("--year", default=None)
    parser.add_argument("--filing-type", default=None)
    parser.add_argument("--source-contains", default=None)
    args = parser.parse_args()

    all_chunks = []

    for filepath in args.files:
        paragraphs, _ = parse_html(filepath)
        chunks = chunk_texts(paragraphs, filepath, year_fallback=args.year)
        all_chunks.extend(chunks)

    if len(all_chunks) == 0:
        raise ValueError("No chunks generated")

    if args.year and not any(str(c.get("year")) == str(args.year) for c in all_chunks):
        print("\n--- Final Answer ---\n")
        print(
            f"No chunks found for year={args.year}. "
            "File paths may not include a year (e.g. *_latest.html). "
            "Use a filename with year like apple_2025_10k.html, then rebuild."
        )
        raise SystemExit(0)

    assign_global_chunk_ids(all_chunks)

    index, all_chunks = build_or_load_index(all_chunks, force_rebuild=args.rebuild)
    
    filtered_chunks = filter_chunks(
    all_chunks,
    company=args.company,
    speaker=args.speaker,
    year=args.year,
    filing_type=args.filing_type,
    source_contains=args.source_contains,
)

    if len(filtered_chunks) == 0:
        print("\n--- Final Answer ---\n")
        print("No chunks match current metadata filters.")
        raise SystemExit(0)

    filtered_texts = [c["text"] for c in filtered_chunks]
    filtered_embeddings = embed_texts(filtered_texts)
    filtered_index = build_faiss_index(filtered_embeddings)

    results = hybrid_retrieve(args.query, filtered_chunks, filtered_index, k=args.k)


    if args.debug:
        print_retrieval_debug(results)

    if args.no_llm:
        answer = "Skipped LLM generation (--no-llm)."
    else:
        answer = try_get_answer(args.query, results)

    print("\n--- Final Answer ---\n")
    print(answer)
