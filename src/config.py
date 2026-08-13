import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file if present
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=True)

# Sync Google API Key variables immediately so SDK gets the correct key
_gemini_key = os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GOOGLE_API_KEY", "").strip()
if _gemini_key:
    os.environ["GOOGLE_API_KEY"] = _gemini_key
    os.environ["GEMINI_API_KEY"] = _gemini_key

class Settings:
    # Pinecone
    PINECONE_API_KEY: str = os.getenv("PINECONE_API_KEY", "")
    PINECONE_INDEX: str = os.getenv("PINECONE_INDEX", "legixo-corpus-index")
    PINECONE_NAMESPACE: str = os.getenv("PINECONE_NAMESPACE", "legal-corpus")

    # LLM Settings
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "openai").lower()  # API Keys (Provide the one corresponding to your LLM_PROVIDER choice)
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")
    
    def __init__(self):
        # Sync GOOGLE_API_KEY env var for Google GenAI SDK compatibility
        if self.GEMINI_API_KEY:
            os.environ["GOOGLE_API_KEY"] = self.GEMINI_API_KEY
            os.environ["GEMINI_API_KEY"] = self.GEMINI_API_KEY
    
    # Model Names
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
    
    # Embeddings
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "")

    # Graph & Retrieval Settings
    MAX_GRAPH_LOOPS: int = int(os.getenv("MAX_GRAPH_LOOPS", "2"))
    TOP_K_RETRIEVAL: int = int(os.getenv("TOP_K_RETRIEVAL", "4"))
    
    # Paths
    CORPUS_DIR: Path = BASE_DIR / "corpus"

    def get_embedding_dimension(self) -> int:
        """Returns vector dimension based on active provider/model."""
        if self.LLM_PROVIDER == "gemini":
            return 3072
        # Default OpenAI text-embedding-3-small dimension
        return 1536

settings = Settings()
