import logging
from typing import List, Dict, Any, Optional
from pinecone import Pinecone, ServerlessSpec
from langchain_core.embeddings import Embeddings
from src.config import settings

logger = logging.getLogger(__name__)

def get_embeddings_model() -> Embeddings:
    """Instantiates the embedding model based on configured provider."""
    if settings.LLM_PROVIDER == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        model_name = settings.EMBEDDING_MODEL or "models/gemini-embedding-001"
        return GoogleGenerativeAIEmbeddings(
            model=model_name,
            google_api_key=settings.GEMINI_API_KEY
        )
    else:
        from langchain_openai import OpenAIEmbeddings
        model_name = settings.EMBEDDING_MODEL or "text-embedding-3-small"
        return OpenAIEmbeddings(
            model=model_name,
            openai_api_key=settings.OPENAI_API_KEY
        )

class PineconeManager:
    """Manages Pinecone index creation, vector upserts, and similarity searches."""

    def __init__(self):
        if not settings.PINECONE_API_KEY:
            raise ValueError("PINECONE_API_KEY is not set in environment variables.")
        
        self.pc = Pinecone(api_key=settings.PINECONE_API_KEY, ssl_verify=False)
        self.index_name = settings.PINECONE_INDEX
        self.namespace = settings.PINECONE_NAMESPACE
        self.embeddings = get_embeddings_model()
        self._ensure_index_exists()

    def _ensure_index_exists(self):
        """Creates or recreates the Pinecone index with the target dimension."""
        existing_indexes = {idx.name: idx for idx in self.pc.list_indexes()}
        required_dim = settings.get_embedding_dimension()

        if self.index_name in existing_indexes:
            idx_desc = self.pc.describe_index(self.index_name)
            if idx_desc.dimension != required_dim:
                logger.info(f"Recreating Pinecone index '{self.index_name}' (dimension mismatch: {idx_desc.dimension} != {required_dim})...")
                self.pc.delete_index(self.index_name)
                existing_indexes.pop(self.index_name, None)

        if self.index_name not in existing_indexes:
            logger.info(f"Creating Pinecone index '{self.index_name}' with dim={required_dim}...")
            self.pc.create_index(
                name=self.index_name,
                dimension=required_dim,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1")
            )
        self.index = self.pc.Index(self.index_name)

    def clear_namespace(self):
        """Deletes all vectors in the configured namespace for clean re-ingestion."""
        try:
            logger.info(f"Clearing namespace '{self.namespace}' in Pinecone...")
            self.index.delete(delete_all=True, namespace=self.namespace)
        except Exception as e:
            logger.warning(f"Failed to clear namespace or namespace already empty: {e}")

    def upsert_chunks(self, chunks: List[Dict[str, Any]]) -> int:
        """
        Embeds and upserts document chunks into Pinecone.
        Each chunk is expected to have 'chunk_id', 'text', and 'source_file'.
        """
        if not chunks:
            return 0

        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.embeddings.embed_documents(texts)

        vectors = []
        for chunk, embedding in zip(chunks, embeddings):
            metadata = {
                "source_file": chunk["source_file"],
                "text": chunk["text"],
                "chunk_id": chunk["chunk_id"],
                "char_length": len(chunk["text"])
            }
            vectors.append({
                "id": chunk["chunk_id"],
                "values": embedding,
                "metadata": metadata
            })

        # Upsert in batches of 100
        batch_size = 100
        total_upserted = 0
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i + batch_size]
            self.index.upsert(vectors=batch, namespace=self.namespace)
            total_upserted += len(batch)

        logger.info(f"Successfully upserted {total_upserted} chunks into Pinecone namespace '{self.namespace}'.")
        return total_upserted

    def similarity_search(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        """
        Embeds user query and searches Pinecone for top-k matching chunks.
        """
        query_embedding = self.embeddings.embed_query(query)
        res = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True,
            namespace=self.namespace
        )

        matches = []
        for match in res.get("matches", []):
            matches.append({
                "score": match.get("score", 0.0),
                "chunk_id": match["metadata"].get("chunk_id", match.id),
                "source_file": match["metadata"].get("source_file", "unknown"),
                "text": match["metadata"].get("text", ""),
            })

        return matches
