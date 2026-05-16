import argparse
from dotenv import load_dotenv

from ingestion import parse_html, chunk_texts, assign_global_chunk_ids
from retrieval import (
    filter_chunks,
    embed_texts,
    build_faiss_index,
    build_or_load_index,
    hybrid_retrieve,
    print_retrieval_debug,
)
from generation import try_get_answer

load_dotenv(".env")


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
    parser.add_argument("--output", default=None, help="Write final answer to this file")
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

    if args.output:
        with open(args.output, "w") as f:
            f.write(answer)
        print(f"\nAnswer written to {args.output}")
