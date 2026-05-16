import re
import time
import ollama

CHUNK_REF_RE = re.compile(r"\[chunk:\s*(\d+)\]", re.IGNORECASE)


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
