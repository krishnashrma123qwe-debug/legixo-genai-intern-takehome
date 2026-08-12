import os
import sys
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Any

# Add project root directory to sys.path so 'src' imports resolve properly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import settings
from src.vectorstore import PineconeManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def load_documents_from_directory(directory_path: Path) -> List[Dict[str, str]]:
    """Loads all text and markdown files from the target directory."""
    documents = []
    if not directory_path.exists():
        logger.error(f"Corpus directory '{directory_path}' does not exist.")
        return documents

    for file_path in sorted(directory_path.glob("*")):
        if file_path.suffix.lower() in [".md", ".txt"]:
            try:
                content = file_path.read_text(encoding="utf-8")
                filename = file_path.name
                documents.append({"filename": filename, "content": content, "path": str(file_path)})
                logger.info(f"Loaded document: {filename} ({len(content)} chars)")
            except Exception as e:
                logger.error(f"Error reading file {file_path}: {e}")
                
    return documents

def chunk_documents(documents: List[Dict[str, str]], chunk_size: int = 500, chunk_overlap: int = 80) -> List[Dict[str, Any]]:
    """Splits loaded documents into chunks with deterministic chunk IDs for idempotent upserts."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    all_chunks = []
    for doc in documents:
        filename = doc["filename"]
        splits = text_splitter.split_text(doc["content"])
        
        for idx, text_block in enumerate(splits):
            chunk_id = f"{filename}#chunk_{idx}"
            all_chunks.append({
                "chunk_id": chunk_id,
                "source_file": filename,
                "text": text_block,
                "index": idx
            })
            
    logger.info(f"Split {len(documents)} document(s) into {len(all_chunks)} chunk(s).")
    return all_chunks

def run_ingestion(reset: bool = False) -> Dict[str, Any]:
    """
    Main ingestion pipeline:
    1. Loads corpus files.
    2. Chunks documents with metadata.
    3. Initializes Pinecone vectorstore.
    4. (Optional) Clears namespace if reset=True.
    5. Embeds and upserts chunks.
    """
    logger.info("Starting ingestion pipeline...")
    docs = load_documents_from_directory(settings.CORPUS_DIR)
    if not docs:
        logger.warning("No documents found to ingest.")
        return {"status": "warning", "message": "No documents found in corpus directory.", "chunks_count": 0}

    chunks = chunk_documents(docs)
    pm = PineconeManager()

    if reset:
        pm.clear_namespace()

    upserted_count = pm.upsert_chunks(chunks)
    return {
        "status": "success",
        "documents_loaded": len(docs),
        "chunks_upserted": upserted_count,
        "namespace": settings.PINECONE_NAMESPACE,
        "index_name": settings.PINECONE_INDEX
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest sample corpus documents into Pinecone vector index.")
    parser.add_argument("--reset", action="store_true", help="Clear Pinecone namespace before ingestion")
    args = parser.parse_args()

    result = run_ingestion(reset=args.reset)
    print("\nIngestion Summary:")
    print(result)
