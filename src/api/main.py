import os
import sys
import logging
from pathlib import Path

# Add project root directory to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from src.config import settings
from src.api.models import AskRequest, AskResponse, IngestRequest, IngestResponse
from src.graph.workflow import run_qa_pipeline
from src.ingest import run_ingestion

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Legixo Gen AI Intern Q&A API",
    description="Agentic Legal Document Q&A API built with LangGraph, Pinecone, and FastAPI.",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", tags=["System"])
def root():
    """Root endpoint welcoming user and directing to interactive documentation."""
    return {
        "message": "Welcome to Legixo Gen AI Legal Document Q&A API",
        "docs_url": "http://127.0.0.1:8000/docs",
        "health_check": "http://127.0.0.1:8000/health",
        "endpoints": {
            "POST /ask": "Submit question for grounded document Q&A",
            "POST /ingest": "Chunk & index corpus into Pinecone"
        }
    }

@app.get("/health", tags=["System"])
def health_check():
    """Returns status and active configuration summary."""
    return {
        "status": "healthy",
        "llm_provider": settings.LLM_PROVIDER,
        "pinecone_index": settings.PINECONE_INDEX,
        "pinecone_namespace": settings.PINECONE_NAMESPACE,
        "max_graph_loops": settings.MAX_GRAPH_LOOPS
    }

@app.post("/ask", response_model=AskResponse, tags=["Q&A"])
def ask_question(payload: AskRequest):
    """
    Main Q&A Endpoint:
    Accepts a user question, runs the LangGraph retrieval & context-grading state machine,
    and returns a grounded answer with document citations and execution trace.
    """
    if not payload.question or not payload.question.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question string cannot be empty."
        )

    try:
        final_state = run_qa_pipeline(payload.question.strip())
        return AskResponse(
            question=final_state["question"],
            answer=final_state["answer"],
            citations=final_state.get("citations", []),
            trace=final_state.get("trace", [])
        )
    except Exception as e:
        logger.error(f"Error processing question: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while executing the graph pipeline: {str(e)}"
        )

@app.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
def ingest_documents(payload: IngestRequest = IngestRequest()):
    """
    Triggers document loading, chunking, embedding, and Pinecone upsertion.
    """
    try:
        result = run_ingestion(reset=payload.reset)
        return IngestResponse(**result)
    except Exception as e:
        logger.error(f"Ingestion failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document ingestion failed: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)
