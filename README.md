# Legixo Gen AI Intern Take-Home — Legal Document Q&A HTTP API

**Author:** Krishna Sharma  
**Repository:** Legal Document Q&A Engine built with Python, LangGraph, Pinecone, and FastAPI.  
**Video Walkthrough:** [Watch 5-10 Min Video Walkthrough](https://youtu.be/YOUR_VIDEO_LINK_HERE) *(Replace with your actual video link)*

---

## Overview

This repository contains my submission for the Legixo Gen AI Intern Take-Home assignment. The goal is to build an agentic Q&A HTTP API that answers user questions strictly based on a provided corpus of fake legal documents (`corpus/`).

The architecture uses:
- **LangGraph (`StateGraph`)** to orchestrate the pipeline with explicit node states, context relevance grading, conditional branching, and safety loop guards.
- **Pinecone Vector Database** for cloud vector storage, similarity search, and source document citation matching.
- **FastAPI** to expose a clean `POST /ask` HTTP API endpoint (no CLI needed for Q&A).
- **Gemini / OpenAI Support** so the system can run flexibly across providers.

---

## 5–10 Minute Video Outline & Demonstration

In the submission video link above, I walk through the full project:
1. **Setup & Environment**: Virtual env creation, `.env` file configuration, and Pinecone setup.
2. **Ingestion Demo**: Running `python src/ingest.py --reset` to show chunking and Pinecone upserting.
3. **Starting the API**: Running `uvicorn src.api.main:app` and inspecting Swagger UI at `/docs`.
4. **API Live Calls (`POST /ask`)**:
   - Calling `POST /ask` with in-corpus questions (e.g. notice period, non-compete duration) and checking returned answers + citations.
   - Calling `POST /ask` with an out-of-corpus question (e.g. "What is the population of Riverside?") showing clean refusal with zero fabricated citations.
5. **LangGraph Architecture**: Pointing at [`docs/langgraph.md`](docs/langgraph.md) and explaining the state graph layout, nodes, conditional edge, and loop limit guard.

---

## Repository Structure

```
legixo-genai-takehome/
├── README.md                   # Setup guide, video link, and API documentation
├── .env.example                # Template for environment variables (no keys committed)
├── .gitignore                  # Git ignore rules
├── requirements.txt            # Python dependencies
├── sample_test_cases.json      # Gold benchmark test suite (19 test cases)
├── sample_test_cases.md        # Human-readable benchmark reference
├── corpus/                     # Legal document notes (01_... to 06_...)
├── docs/
│   └── langgraph.md            # LangGraph state graph architecture & mermaid diagram
├── src/
│   ├── config.py               # Settings loader & env variable manager
│   ├── vectorstore.py          # Pinecone index manager & vector search
│   ├── ingest.py               # Document loading, chunking & Pinecone upsert
│   ├── graph/
│   │   ├── state.py            # QAState TypedDict schema
│   │   ├── nodes.py            # Graph node functions (retrieve, grade, answer, not_found)
│   │   └── workflow.py         # StateGraph assembly & conditional router edge
│   └── api/
│       ├── models.py           # Pydantic API request & response models
│       └── main.py             # FastAPI server application
└── eval/
    └── run_eval.py             # Evaluation runner script against sample_test_cases.json
```

---

## Setup & Installation Guide

### 1. Prerequisites
- **Python**: Version 3.10 or higher.
- **Pinecone Account**: Free tier Pinecone API key.
- **LLM API Key**: OpenAI key (`OPENAI_API_KEY`) or Google Gemini key (`GEMINI_API_KEY`).

### 2. Clone & Setup Virtual Environment

```bash
# Clone repository
git clone https://github.com/krishnashrma123qwe-debug/legixo-genai-takehome.git
cd legixo-genai-takehome

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# macOS / Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Environment Configuration (`.env`)

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Edit `.env` with your API keys:

```env
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX=legixo-corpus-index
PINECONE_NAMESPACE=legal-corpus

# Provider choice: "gemini" or "openai"
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key_here

# Maximum execution loops guard
MAX_GRAPH_LOOPS=2
TOP_K_RETRIEVAL=4
```

---

## Pinecone Checklist & Document Ingestion

To chunk the legal documents in `corpus/` and index them in Pinecone:

```bash
# Run ingestion (creates index if missing & upserts vectors)
python src/ingest.py

# To reset namespace and re-ingest cleanly:
python src/ingest.py --reset
```

### Pinecone Details:
- **Idempotency**: Chunks use deterministic IDs: `{filename}#chunk_{idx}`. Re-running ingestion updates existing records without duplicate vector creation.
- **Namespace Reset**: Passing `--reset` clears the configured namespace in Pinecone before upserting.

---

## Running the HTTP API Server

Start the API server with `uvicorn`:

```bash
python -m uvicorn src.api.main:app --reload --port 8000
```

The API will be active at `http://127.0.0.1:8000`.  
Open `http://127.0.0.1:8000/docs` in your browser for the interactive Swagger API documentation.

---

## API Testing Examples (`curl` / Postman)

### 1. In-Corpus Question (Sample Answer with Citations)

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
  "answer": "Either party may terminate the employment agreement by providing 60 days written notice to the other party.",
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

### 2. Unanswerable / Out-of-Corpus Question (Clean Refusal)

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

## LangGraph Layout & State Flow

The core workflow is built using LangGraph's `StateGraph` in `src/graph/workflow.py`.

```
                  [ START ]
                      │
                      ▼
               1. retrieve_node  ─────► (Queries Pinecone for Top-K Chunks)
                      │
                      ▼
            2. grade_context_node ─────► (LLM + Cosine Score Thresholding)
                      │
           ┌──────────┴──────────┐
           │ Conditional Edge    │
           │ route_after_grading │
           └──────────┬──────────┘
                      │
       ┌──────────────┴──────────────┐
       │                             │
       ▼                             ▼
(is_relevant == True)        (is_relevant == False OR loop_count > MAX)
3. generate_answer_node      4. not_found_node
       │                             │
       └──────────────┬──────────────┘
                      │
                      ▼
                   [ END ]
```

### Nodes Breakdown:
1. `retrieve`: Embeds question and queries Pinecone vector store.
2. `grade_context`: Evaluates if retrieved chunks contain relevant facts.
3. `generate_answer`: Writes answer grounded *only* in context, returning precise file citations.
4. `not_found`: Triggered when question cannot be answered from corpus or when `MAX_GRAPH_LOOPS` is exceeded.

For full architectural details, see [`docs/langgraph.md`](docs/langgraph.md).

---

## Running Automated Evaluation Benchmark

To run all 19 gold test cases from `sample_test_cases.json`:

```bash
python eval/run_eval.py
```

This runs the benchmark, displays a formatted pass/fail summary table, and writes detailed JSON results to `eval/eval_results.json`.