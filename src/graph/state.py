from typing import TypedDict, List, Dict, Any

class Citation(TypedDict):
    source_file: str
    snippet: str

class QAState(TypedDict):
    question: str
    retrieved_chunks: List[Dict[str, Any]]
    is_relevant: bool
    answer: str
    citations: List[Citation]
    trace: List[str]
    loop_count: int
