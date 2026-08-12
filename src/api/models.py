from pydantic import BaseModel, Field
from typing import List, Optional

class AskRequest(BaseModel):
    question: str = Field(..., description="User question to be answered using the corpus documents.")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "question": "What notice period applies when Bluecrest or Priya Nambiar ends the employment agreement?"
                }
            ]
        }
    }

class CitationItem(BaseModel):
    source_file: str = Field(..., description="Filename of the cited document.")
    snippet: str = Field(..., description="Relevant text snippet from the document chunk.")

class AskResponse(BaseModel):
    question: str
    answer: str
    citations: List[CitationItem]
    trace: List[str]

class IngestRequest(BaseModel):
    reset: bool = Field(default=False, description="Whether to clear the Pinecone namespace prior to ingestion.")

class IngestResponse(BaseModel):
    status: str
    documents_loaded: Optional[int] = 0
    chunks_upserted: Optional[int] = 0
    namespace: Optional[str] = ""
    index_name: Optional[str] = ""
    message: Optional[str] = None
