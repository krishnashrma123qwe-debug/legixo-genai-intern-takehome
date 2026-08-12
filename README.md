# Legixo Gen AI Intern Take-Home — Legal Document Q&A HTTP API

**Author:** Krishna Sharma  
**Repository:** Legal Document Q&A Engine built with Python, LangGraph, Pinecone, and FastAPI.

---

## Executive Summary

This project implements a production-grade **HTTP API** for answering questions strictly grounded in legal document notes (`corpus/`).

Key technical highlights:
- **LangGraph State Graph (`StateGraph`)**: Modular agent workflow featuring document retrieval, relevance grading, conditional branching (grounded path vs. out-of-corpus refusal path), and recursion loop limits.
- **Pinecone Vector Database**: Real cloud vector search with deterministic chunk IDs (`{filename}#chunk_{idx}`) for idempotent re-ingestion.
- **Strict Grounding & Zero-Hallucination Policy**: Out-of-corpus questions (e.g. population of Riverside) are caught by context grading and routed to clean refusal without fabricated citations.
- **Multi-Provider LLM Support**: Native compatibility with both **OpenAI** (`gpt-4o-mini` / `text-embedding-3-small`) and **Google Gemini** (`gemini-1.5-flash` / `text-embedding-004`).
- **Automated Evaluation Benchmark**: Includes `eval/run_eval.py` to evaluate the 16 in-corpus + 3 out-of-corpus test cases from Legixo's gold test suite.

---

## Repository Structure

```
legixo-genai-takehome/
├── README.md                   # Complete candidate guide & setup instructions
├── .env.example                # Template for environment variables (keys excluded)
├── .gitignore                  # Git ignore rules
├── requirements.txt            # Python dependencies
├── sample_test_cases.json      # Gold benchmark test suite (19 cases)
├── sample_test_cases.md        # Human-readable test suite reference
├── corpus/                     # Sample legal notes (01_... to 06_...)
├── docs/
│   └── langgraph.md            # Detailed LangGraph state graph architecture & diagram
├── src/
│   ├── config.py               # Configuration & env variable loader
│   ├── vectorstore.py          # Pinecone index manager & similarity retriever
│   ├── ingest.py               # Document chunker & vector upsert script
│   ├── graph/
│   │   ├── state.py            # TypedDict state schema
│   │   ├── nodes.py            # Graph node functions (retrieve, grade, answer, not_found)
│   │   └── workflow.py         # StateGraph assembly & conditional router
│   └── api/
│       ├── models.py           # Pydantic schemas (AskRequest, AskResponse, Citation)
│       └── main.py             # FastAPI server application
└── eval/
    └── run_eval.py             # Benchmark evaluator against sample_test_cases.json
```

---

## Quickstart Guide

### 1. Prerequisites & Virtual Environment Setup

Ensure Python 3.10 or newer is installed on your system.

```bash
# Clone the repository
git clone https://github.com/krishnashrma123qwe-debug/legixo-genai-takehome.git
cd legixo-genai-takehome

# Create a virtual environment
python -m venv venv

# Activate virtual environment
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On macOS / Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

### 2. Environment Configuration

Copy `.env.example` to `.env` and fill in your Pinecone and LLM API keys:

```bash
cp .env.example .env
```

Edit `.env`:
```env
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX=legixo-corpus-index
PINECONE_NAMESPACE=legal-corpus

# Provider choice: "openai" or "gemini"
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-proj-your-key-here

# Maximum execution loops guard
MAX_GRAPH_LOOPS=2
TOP_K_RETRIEVAL=4
```

---

### 3. Pinecone Indexing & Document Ingestion

To chunk the legal notes in `corpus/` and index them in Pinecone:

```bash
# Run ingestion script (creates index if missing & upserts vectors)
python src/ingest.py

# To clear namespace and re-ingest from scratch (Idempotent):
python src/ingest.py --reset
```

> **Pinecone Checklist**:
> - **Idempotency**: Each chunk is assigned a deterministic ID: `{filename}#chunk_{idx}`. Running ingestion multiple times updates existing vector records without creating duplicate entries.
> - **Namespace Reset**: Passing `--reset` invokes `index.delete(delete_all=True, namespace=namespace)` prior to upsert.

---

### 4. Running the HTTP API Server

Start the FastAPI server:

```bash
python -m uvicorn src.api.main:app --reload --port 8000
```

The API server will run at `http://127.0.0.1:8000`.  
Interactive OpenAPI / Swagger documentation is available at: `http://127.0.0.1:8000/docs`.

---

## API Usage Examples

### `POST /ask`

#### Request:
```bash
curl -X POST "http://127.0.0.1:8000/ask" \
     -H "Content-Type: application/json" \
     -d '{"question": "What notice period applies when Bluecrest or Priya Nambiar ends the employment agreement?"}'
```

#### Response:
```json
{
  "question": "What notice period applies when Bluecrest or Priya Nambiar ends the employment agreement?",
  "answer": "The employment agreement requires 60 days written notice when either Bluecrest or Priya Nambiar ends the agreement. During the notice period, the employee must return laptops, access badges, and source code access.",
  "citations": [
    {
      "source_file": "02_employment_agreement_excerpt.md",
      "snippet": "Either party may terminate this employment agreement by providing 60 days written notice to the other party..."
    }
  ],
  "trace": [
    "Node [retrieve]: Found 4 potential chunks from Pinecone.",
    "Node [grade_context]: Graded relevance = True (LLM evaluation: 'YES', top similarity score: 0.8421, loop=1).",
    "Node [generate_answer]: Answer successfully generated with 1 document citation(s)."
  ]
}
```

---

### Out-of-Corpus Query Handling

#### Request:
```bash
curl -X POST "http://127.0.0.1:8000/ask" \
     -H "Content-Type: application/json" \
     -d '{"question": "What is the population of Riverside city?"}'
```

#### Response:
```json
{
  "question": "What is the population of Riverside city?",
  "answer": "I am unable to answer this question based on the provided document corpus as no relevant facts were found.",
  "citations": [],
  "trace": [
    "Node [retrieve]: Found 4 potential chunks from Pinecone.",
    "Node [grade_context]: Graded relevance = False (LLM evaluation: 'NO', top similarity score: 0.1820, loop=1).",
    "Node [not_found]: Out-of-corpus query or insufficient context. Returning refusal message without citations."
  ]
}
```

---

## Automated Benchmark Evaluation

To execute the gold evaluation suite against all 19 test cases in `sample_test_cases.json`:

```bash
python eval/run_eval.py
```

This runs the benchmark and saves results to `eval/eval_results.json`.

---

## Video Submission Outline (5–10 Minutes)

1. **Introduction & Stack Overview (1 min)**:
   - Introduce yourself (Krishna Sharma) and project architecture (LangGraph + Pinecone + FastAPI).
2. **Environment & Setup (1 min)**:
   - Show `.env.example`, Pinecone index dashboard, and virtual environment setup.
3. **Ingestion Demo (1.5 min)**:
   - Run `python src/ingest.py --reset` in terminal and highlight Pinecone vector upsert log output.
4. **API Live Call & In-Corpus Questions (2 min)**:
   - Launch FastAPI (`uvicorn src.api.main:app`).
   - Execute `curl` / Postman requests for in-corpus legal questions (e.g. notice period, non-compete duration, civil suit CV-2024-8812).
   - Point out returned answer, accurate source file citations, and graph trace steps.
5. **Out-of-Corpus Refusal Demo (1.5 min)**:
   - Submit out-of-corpus query (e.g. "What is the population of Riverside?").
   - Demonstrate clean refusal output with 0 fabricated citations.
6. **LangGraph Diagram Walkthrough (2 min)**:
   - Open `docs/langgraph.md`, explain `StateGraph`, node functions (`retrieve`, `grade_context`, `generate_answer`, `not_found`), conditional router edge, and loop guard.
#   l e g i x o - g e n a i - i n t e r n - t a k e h o m e  
 