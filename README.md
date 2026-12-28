# EDGAR RAG Assistant

An agentic retrieval-augmented generation app for researching SEC filings and earnings transcripts. It can retrieve indexed documents, search for new filings when needed, and answer questions with sources and an agent trace.

## Tech stack

- Python, FastAPI, and Google Gemini
- Sentence Transformers, FAISS, and BM25 hybrid retrieval
- Next.js, React, TypeScript, and Tailwind CSS

## Run locally

### Backend

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install fastapi uvicorn
```

Create a `.env` file:

```env
GEMINI_API_KEY=your-api-key
SEC_USER_AGENT=Your Name your-email@example.com
```

Then start the API:

```bash
uvicorn api:app --reload
```

The API runs at `http://localhost:8000`. Useful endpoints include:

- `POST /agent/query` — ask the agent a question
- `POST /query` — query the existing knowledge base
- `GET /filings` — list indexed filings

### Frontend

```bash
cd frontend
npm install
npm run dev
```

The web app runs at `http://localhost:3000`. Set `NEXT_PUBLIC_API_BASE` in `frontend/.env.local` if the backend uses another URL.

## Command-line usage

Run the ingestion and retrieval pipeline directly:

```bash
python main.py --files data/example.html --query "What were the main risks?" --rebuild
```

## System design

### Overview

The assistant answers querires pertaining to public companies from the actual source documents instead of the LLM's actual memory. The user asks a question and the system will either 1. search the existing knolwedge base of SEC filings for the most relevant content or 2. if the filing is missing from the KB index, it will search for the company 10k metadata on the actual website and download the HTML from it, and then pass it on to the chunking and embedding services. It uses the SEC Edgar's Public API endpoints(ticker map, filing history, and the filing history).

![SEC Analyst home screen with the indexed filings sidebar](docs/ui-home.png)

### Architecture

The system is a three-tier local app: a Next.js chat UI, a FastAPI backend, and a Python RAG stack that owns ingestion, retrieval, generation, and optional EDGAR acquisition. The frontend never talks to EDGAR or the index directly. It calls the backend, which holds one shared knowledge base for the life of the process.

```mermaid
flowchart LR
    UI[Next.js UI] -->|POST /agent/query| API[FastAPI]
    UI -->|GET /filings| API
    API --> Agent[Gemini agent loop]
    Agent --> Tools[Agent tools]
    Tools --> KB[Knowledge base]
    Tools --> EDGAR[SEC EDGAR JSON APIs]
    Tools --> Ingest[Parse / chunk / embed]
    Ingest --> KB
    KB --> Retrieve[Hybrid retrieval]
    Retrieve --> Agent
    Agent --> UI
    API -->|POST /query| Retrieve
    CLI[main.py] --> Ingest
    CLI --> Retrieve
    Retrieve --> Gen[Cited generation]
```

- Web UI: The chatbot sends the query to the query POST endpoint and loads the sidebar data. After it refreshes the filing list, the agent would have ingested a new 10k
- Agent Path: Gemini will load the tool calls. The agent script will start a loop, execute the tools in order, feed results back and stop when the model returns a full cited answer or hits the output capacity.
- Tools available: Inspecting the corpus, retrieving 10K data on EDGAR, downloading and indexing the filing, and retrieving the passages.
- Classic RAG path: Main script searches only what is previously indexed and does not invoke the EDGAR API.
- Shared Knowledge base is loaded through the api script for both paths.

### Ingestion pipeline
The ingestion service converts the HTML filing into chunks that can be searched, adds them to the KB, and the the parse and chunk steps are executed. The agent has a ingestion filing tool that handles the ingestion for newly downloaded 10k data straight from EDGAR. 

Process:
1. Acquire the HTML
2. Parse Paragraphs using BeautifulSoup. Walks through the html tags and extracts the speaker. The parser is smart enough to label filings with unclear speakers as unknown.
3. Chunk filing text by grouping them into specific window sizes with one paragraph o verlap
Each chunk will have:
- `text` — the joined paragraph window
- `source` — the local file path
- `company`, `year`, `filing_type`, `speaker`, `quarter`
- `chunk_id` — assigned later
4. Assign chunk IDs:
    Global chunk ids number chunks in corpus order. The chunk id is both the position in the chunk list and the FAISS row id. (FAISS is Facebook's library used to find the nearest vectors to the current queried vector. It is used here to perform the similarity search for semantic meaning)/
5. Embed an index
Each chunk is embedded with `all-MiniLM-L6-v2`. Vectors are L2-normalized and stored in a FAISS `IndexFlatIP` index, so inner product equals cosine similarity.
- `main.py --rebuild` builds a new index from the files you passed and writes `faiss.index` and `chunks.pkl`.
- Agent ingest appends new vectors to the live index instead of rebuilding it. The first filing in an empty corpus builds the index. BM25 is dropped and rebuilt on the next query, because the lexical index does not grow in place.

### Retrieval pipeline
The retrieval process will find the passages most similar and those that should be shown to the LLM. Each query will use the same type of search: FAISS lookup, BM25 keyword search, Reciprocal Reranking.
Process:
1. Optional metadata filtering performed
2. Dense search with FAISS
3. Sparse Search with BM25
4. Merge the two rankings together
5. Return the chunk records by the IDs.

### Generation and citations

Generation writes the final answer from retrieved passages. The model is instructed to use only that evidence, and every factual sentence is expected to cite a chunk ID. After generation, the server checks those IDs.

There are two generation paths. `main.py` and `POST /query` retrieve first, then call `try_get_answer`. The agent path retrieves through `rag_retrieve`, then Gemini writes the answer itself. Both paths share the same citation format and the same validator.

**1. Pack the retrieved context**

`build_cited_context` turns the retrieved chunks into a prompt block. Each passage is labeled with its `chunk_id`, source path, and speaker:

```text
[chunk:42] [source:data/aapl_2025_10K.html] [speaker:Unknown] Apple faces risks related to...
```

![Cited Microsoft 10-K answer with verified chunk citations](docs/cited-answer.png)

### Agent loop and tools
The agent path is used by the web UI, `POST /agent/query`, and `python agent.py "..."`. Classic `/query` skips this loop and only searches the existing index.
Agent grows the index if the requested 10k doesnt exist in the KB, it looks up the filing on EDGAR, ingests it, and then retrieves and answers.

Loop Process:
1. Gemini will receive the user question and return tool calls or final answer
2. IF the model requests tools, the loop will run each call in order through the dispatch service
3. Each result output is stored in the trace and sent back to the LLM as a function response.
4. THe loop will repeat until the model reeturns with no tool calls, a model call fails, or if 8 iterations will be used up.

**Workflow rules**
The system instruction tells the model:
- Cite only passages returned by `rag_retrieve`. It has no filings memorized.
- Check the knowledge base before ingesting.
- If the filing is missing, search EDGAR, ingest once, then retrieve.
- Do not ingest the same accession number twice.
- When comparing companies, index every company’s filing before retrieving.
- Produce a final answer only after `rag_retrieve` has returned supporting passages, and cite them by `chunk_id`.
A typical already-indexed question is `kb_check` → `rag_retrieve` → answer. A missing filing is typically `kb_check` → `sec_search` → `ingest_filing` → `rag_retrieve` → answer.
**Tools**
| Tool | What it does |
|---|---|
| `kb_check` | Reports whether a filing is already indexed, by accession number or by company/year/type. Always returns the list of indexed filings. |
| `sec_search` | Resolves a ticker or company name through EDGAR’s public APIs and returns latest 10-K metadata: CIK, accession number, year, and document URL. |
| `ingest_filing` | Downloads that HTML, parses and chunks it, embeds it, and appends it to the knowledge base. Skips the download if the accession number is already present. |
| `rag_retrieve` | Hybrid search over the local index, optionally filtered by company, year, or filing type. Returns passages with the `chunk_id`s the answer must cite. |

![Agent reasoning trace showing knowledge-base check and retrieval steps](docs/agent-trace.png)

### Data model and storage
- Each chunk is a record with `text`, `chunk_id`, `source`, `company`, `year`, `filing_type`, `speaker`, and `quarter`; agent-ingested filings also store `accession_number`, `ticker`, and `url`.
- `chunk_id` is the row number in both the chunk list and the FAISS index, which is how a citation points at a real passage.
- The corpus is persisted as `chunks.pkl` plus `faiss.index`; downloaded HTML lives in `data/`, and BM25 is rebuilt in memory from the chunk texts.
- Accession number is the ingest dedupe key, and a process lock keeps the index and chunk list aligned when a filing is appended.

### API
- `GET /` is a health check that confirms the FastAPI server is running.
- `POST /query` runs classic RAG on the existing knowledge base, with optional metadata filters, `k`, and `no_llm`, and returns the answer plus retrieved `sources`.
- `POST /agent/query` lets Gemini acquire a missing 10-K if needed, then returns the answer, `citations_valid`, and the tool trace.
- `GET /filings` returns corpus size and indexed company/year/type counts; both query endpoints share one in-memory knowledge base.

## Application tradeoffs

### Chunking strategy

- Filings are split into short overlapping passages so the model only sees the parts that matter.
- Overlap helps keep related sentences together, but the split is by paragraph count, not by 10-K section.

### Embedding model

- A small local model turns passages and questions into meaning-based vectors, which is fast enough to run on a laptop.
- A larger model would likely rank passages more accurately, at the cost of speed and size.

### Hybrid retrieval and rank fusion

- The app combines meaning search and keyword search, because filings need both similar ideas and exact terms like tickers or dollar amounts.
- The two result lists are merged by rank, which is simple and effective, but the top passage is not given a second, slower quality check.

### Vector index

- FAISS stores one vector per passage and finds the closest matches exactly, which works well while the corpus is small.
- New filings are added onto the existing index instead of rebuilding it, which is faster for the agent’s on-demand ingest.

### Language models

- Regular questions are answered by a small local model; the agent path is built around Gemini, which can also choose tools.
- The local model is cheap and private, while a larger hosted model is more likely to follow the citation rules.

### Agentic design

- The model can fetch a missing 10-K and then answer from it, so questions are not limited to filings already in the index.
- That flexibility adds extra steps and time, and the model chooses the tool order rather than following a hard-coded script.

### Known limitations

- The agent currently fetches the latest 10-K only, and it does not automatically pull older filings or earnings transcripts.
- Citation checks confirm that cited passage IDs exist, but they do not prove every sentence is fully supported by those passages.

### Future work

- Add earnings-transcript search and ingest, and re-rank retrieved passages before the model writes an answer.
- Measure retrieval and citation quality with a small set of test questions that have known supporting passages.
