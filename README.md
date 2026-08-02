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
