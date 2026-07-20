"""Agent-callable tools wrapping the existing RAG pipeline.

Each tool returns a plain JSON-serializable dict: it goes back to the model as a
function response, so failures are returned as {"error": ...} rather than raised.
An exception would abort the loop; an error dict lets the agent recover (retry a
different ticker, answer without the filing, say what it could not find).
"""
import os
import urllib.request

from ingestion import chunk_texts, parse_html
from sec_edgar import find_latest_10k, get_user_agent

DATA_DIR = "data"


def sec_search(company, knowledge_base=None):
    """Find the latest 10-K on EDGAR for a ticker or company name."""
    try:
        filing = find_latest_10k(company)
    except LookupError as e:
        return {"error": str(e), "company": company}
    except RuntimeError as e:
        return {"error": f"EDGAR request failed: {e}"}

    return {
        "company": filing["company"],
        "ticker": filing["ticker"],
        "cik": filing["cik"],
        "filing_type": filing["form"],
        "year": filing["year"],
        "filing_date": filing["filing_date"],
        "report_date": filing["report_date"],
        "accession_number": filing["accession_number"],
        "url": filing["url"],
    }


def kb_check(knowledge_base, accession_number=None, company=None, year=None, filing_type=None):
    """Report whether a filing is already indexed, to avoid re-ingesting it."""
    if accession_number:
        return {
            "exists": knowledge_base.has_filing(accession_number),
            "accession_number": accession_number,
            "indexed_filings": knowledge_base.companies(),
        }

    matches = [
        f for f in knowledge_base.companies()
        if (company is None or str(f["company"]).lower() == str(company).lower())
        and (year is None or str(f["year"]) == str(year))
        and (filing_type is None or str(f["filing_type"]).lower() == str(filing_type).lower())
    ]
    return {
        "exists": bool(matches),
        "matches": matches,
        "indexed_filings": knowledge_base.companies(),
    }


def _download(url, destination):
    request = urllib.request.Request(url, headers={"User-Agent": get_user_agent()})
    with urllib.request.urlopen(request, timeout=60) as response:
        body = response.read()
    with open(destination, "wb") as f:
        f.write(body)
    return len(body)


def ingest_filing(
    knowledge_base,
    url,
    company,
    year,
    accession_number,
    filing_type="10-K",
    ticker=None,
):
    """Download, parse, chunk, embed and index a filing.

    Reuses the CLI ingestion path unchanged; only the metadata is overridden,
    because chunk_texts infers company and year from the filename and would
    label anything outside its hardcoded list as "Unknown" -- which
    filter_chunks matches exactly, making the filing unfilterable.
    """
    if knowledge_base.has_filing(accession_number):
        return {
            "status": "skipped",
            "reason": "already indexed",
            "accession_number": accession_number,
            "chunks_added": 0,
        }

    os.makedirs(DATA_DIR, exist_ok=True)
    slug = (ticker or company or "filing").lower().replace(" ", "_")
    path = os.path.join(DATA_DIR, f"{slug}_{year}_{filing_type.replace('-', '')}.html")

    try:
        size = _download(url, path)
    except Exception as e:
        return {"error": f"download failed: {e}", "url": url}

    paragraphs, _ = parse_html(path)
    if not paragraphs:
        return {"error": "no text extracted from filing", "url": url, "path": path}

    chunks = chunk_texts(paragraphs, path, year_fallback=year)
    if not chunks:
        return {"error": "no chunks produced from filing", "path": path}

    for chunk in chunks:
        chunk["company"] = company
        chunk["year"] = str(year)
        chunk["filing_type"] = filing_type
        chunk["accession_number"] = accession_number
        chunk["ticker"] = ticker
        chunk["url"] = url

    added = knowledge_base.add_chunks(chunks)

    return {
        "status": "ingested",
        "company": company,
        "year": str(year),
        "filing_type": filing_type,
        "accession_number": accession_number,
        "chunks_added": added,
        "bytes_downloaded": size,
        "path": path,
        "corpus_size": len(knowledge_base.chunks),
    }


def rag_retrieve(knowledge_base, question, company=None, year=None, filing_type=None, k=8):
    """Retrieve chunks relevant to a question, optionally filtered by metadata."""
    results = knowledge_base.retrieve(
        question,
        k=k,
        company=company,
        year=year,
        filing_type=filing_type,
    )

    if not results:
        return {
            "chunks": [],
            "note": "No chunks matched. The filing may not be ingested yet, or "
                    "the metadata filters may be too narrow.",
            "indexed_filings": knowledge_base.companies(),
        }

    return {
        "chunks": [
            {
                "chunk_id": c["chunk_id"],
                "company": c.get("company"),
                "year": c.get("year"),
                "source": c.get("source"),
                "text": c["text"],
            }
            for c in results
        ],
        "count": len(results),
    }


# Gemini function declarations. knowledge_base is injected by the dispatcher and
# is deliberately absent here -- the model must not see or supply it.
TOOL_SCHEMAS = [
    {
        "name": "sec_search",
        "description": (
            "Find the latest 10-K annual report filed with the SEC for a company. "
            "Accepts a ticker (AAPL) or a company name (Apple). Returns filing "
            "metadata including the accession number and document URL. Call this "
            "before ingest_filing."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "company": {
                    "type": "string",
                    "description": "Ticker symbol or company name, e.g. 'TSLA' or 'Tesla'.",
                },
            },
            "required": ["company"],
        },
    },
    {
        "name": "kb_check",
        "description": (
            "Check whether a filing is already in the knowledge base before "
            "ingesting it. Prefer accession_number for an exact check; use "
            "company/year to see what is indexed. Always returns the full list "
            "of indexed filings."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "accession_number": {
                    "type": "string",
                    "description": "EDGAR accession number from sec_search, e.g. '0001628280-26-003952'.",
                },
                "company": {"type": "string", "description": "Company name to look for."},
                "year": {"type": "string", "description": "Fiscal year, e.g. '2025'."},
                "filing_type": {"type": "string", "description": "Filing type, e.g. '10-K'."},
            },
            "required": [],
        },
    },
    {
        "name": "ingest_filing",
        "description": (
            "Download a filing, parse and chunk it, embed it and add it to the "
            "knowledge base so it becomes searchable. Only call this after "
            "sec_search supplies the URL and metadata, and only if kb_check "
            "reports the filing is not already indexed. This is slow (downloads "
            "and embeds a large document), so never call it twice for the same "
            "accession number."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Document URL from sec_search."},
                "company": {"type": "string", "description": "Company name from sec_search."},
                "year": {"type": "string", "description": "Fiscal year from sec_search."},
                "accession_number": {"type": "string", "description": "Accession number from sec_search."},
                "filing_type": {"type": "string", "description": "Filing form type, e.g. '10-K'."},
                "ticker": {"type": "string", "description": "Ticker symbol from sec_search."},
            },
            "required": ["url", "company", "year", "accession_number"],
        },
    },
    {
        "name": "rag_retrieve",
        "description": (
            "Retrieve passages from indexed filings that are relevant to a "
            "question. Returns chunks with chunk_id values that must be used "
            "for citations. Filter by company or year to narrow results; omit "
            "filters to search across all filings when comparing companies."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "The question or topic to retrieve passages for.",
                },
                "company": {
                    "type": "string",
                    "description": "Exact company name as reported by kb_check, e.g. 'Tesla, Inc.'.",
                },
                "year": {"type": "string", "description": "Fiscal year, e.g. '2025'."},
                "filing_type": {"type": "string", "description": "Filing type, e.g. '10-K'."},
                "k": {"type": "integer", "description": "Number of passages to return (default 8)."},
            },
            "required": ["question"],
        },
    },
]

TOOL_FUNCTIONS = {
    "sec_search": sec_search,
    "kb_check": kb_check,
    "ingest_filing": ingest_filing,
    "rag_retrieve": rag_retrieve,
}


def dispatch(name, args, knowledge_base):
    """Run a tool call from the model, injecting the knowledge base.

    Unknown names and bad arguments come back as error dicts because the model
    chose them: raising would abort the loop, while an error lets it correct
    the call on the next turn.
    """
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return {"error": f"unknown tool {name!r}", "available": sorted(TOOL_FUNCTIONS)}

    try:
        if name == "sec_search":
            return func(**args)
        return func(knowledge_base, **args)
    except TypeError as e:
        return {"error": f"invalid arguments for {name}: {e}"}
