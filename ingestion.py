import re
from bs4 import BeautifulSoup

SPEAKER_RE = re.compile(r'^([A-Z][A-Z\s\.]{1,40}):$')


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


def assign_global_chunk_ids(chunks, start=0):
    """Number chunks from `start`.

    chunk_id doubles as the FAISS row id, so ingesting into a live corpus must
    pass start=len(corpus) to append rather than renumber existing chunks.
    """
    for i, chunk in enumerate(chunks, start=start):
        chunk["chunk_id"] = i
