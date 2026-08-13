# LangGraph Architecture & Flow Specification

This document details the **LangGraph** state graph implementation for the Legixo Gen AI Intern Take-Home assignment.

---

## 1. Graph State Schema (`QAState`)

The workflow operates on a typed dictionary (`QAState`) passed between graph nodes:

```python
from typing import TypedDict, List, Dict, Any

class Citation(TypedDict):
    source_file: str
    snippet: str

class QAState(TypedDict):
    question: str                   # Raw question asked by user
    retrieved_chunks: List[Dict]    # Document chunks returned by Pinecone
    is_relevant: bool               # Relevance grading boolean
    answer: str                     # Generated response or refusal message
    citations: List[Citation]       # List of cited source documents
    trace: List[str]                # Execution log of graph traversal
    loop_count: int                 # Safety loop counter
```

---

## 2. Graph Nodes Breakdown

### Node 1: `retrieve`
- **Function**: Queries Pinecone vector store using vector similarity search (`cosine` distance).
- **Input**: `question` string.
- **Output**: Top-$K$ document chunks with metadata (`source_file`, `chunk_id`, `text`, `score`).
- **Trace Entry**: `Node [retrieve]: Found X potential chunks from Pinecone.`

### Node 2: `grade_context`
- **Function**: Assesses whether the retrieved document snippets contain factual evidence relevant to the question.
- **Logic**: Combines LLM prompt evaluation with a vector similarity threshold (`score >= 0.35`).
- **Branching Decision**:
  - Sets `is_relevant = True` if evidence exists.
  - Sets `is_relevant = False` if query is out-of-corpus or lacks grounding facts.
- **Loop Guard**: Increments `loop_count` on each pass.

### Node 3: `generate_answer`
- **Function**: Runs strict LLM generation conditioned *only* on the retrieved chunks.
- **Constraints**: Enforces 0 hallucination policy and extracts source file citations (`01_matter_memo_arvind_v_northfield.md`, etc.).
- **Terminal Node**: Directs state to `END`.

### Node 4: `not_found`
- **Function**: Handles out-of-corpus or unanswerable queries.
- **Output**: Returns standard refusal message ("I am unable to answer this question based on the provided document corpus as no relevant facts were found.") with empty citations list (`[]`).
- **Terminal Node**: Directs state to `END`.

---

## 3. Visual Workflow Diagram

```mermaid
flowchart TD
    START(["User Request: POST /ask"]) --> Retrieve["retrieve_node"]
    Retrieve --> Pinecone[("Pinecone Vector DB")]
    Pinecone -->|"Top-K Chunks"| Grade["grade_context_node"]
    
    Grade --> Check{"Conditional Edge: route_after_grading"}
    
    Check -->|"is_relevant == True"| Generate["generate_answer_node"]
    Check -->|"is_relevant == False"| NotFound["not_found_node"]
    Check -->|"loop_count > MAX_GRAPH_LOOPS"| NotFound
    
    Generate --> END(["Return JSON Response + Citations"])
    NotFound --> END
```

---

## 4. Conditional Edge & Safety Loop Guard

Routing after grading is controlled by `route_after_grading(state)`:

```python
def route_after_grading(state: QAState) -> str:
    if state.get("loop_count", 0) > settings.MAX_GRAPH_LOOPS:
        return "not_found"
    if state.get("is_relevant", False):
        return "generate_answer"
    return "not_found"
```

This guarantees:
1. Deterministic branching based on factual groundings.
2. Protection against infinite graph execution loops.
