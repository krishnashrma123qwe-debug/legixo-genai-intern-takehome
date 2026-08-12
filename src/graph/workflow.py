import logging
from langgraph.graph import StateGraph, END
from src.graph.state import QAState
from src.graph.nodes import (
    retrieve_node,
    grade_context_node,
    generate_answer_node,
    not_found_node
)
from src.config import settings

logger = logging.getLogger(__name__)

def route_after_grading(state: QAState) -> str:
    """
    Conditional router edge:
    1. Checks if maximum loop execution limit is reached to prevent infinite graph execution.
    2. Routes to 'generate_answer' if retrieved chunks are graded as relevant.
    3. Routes to 'not_found' for unanswerable / out-of-corpus queries.
    """
    loop_count = state.get("loop_count", 0)
    is_relevant = state.get("is_relevant", False)

    if loop_count > settings.MAX_GRAPH_LOOPS:
        logger.warning(f"Graph loop guard triggered ({loop_count} > {settings.MAX_GRAPH_LOOPS}). Routing to 'not_found'.")
        return "not_found"

    if is_relevant:
        return "generate_answer"
    else:
        return "not_found"

def build_qa_graph():
    """Constructs and compiles the LangGraph StateGraph workflow."""
    workflow = StateGraph(QAState)

    # 1. Register nodes
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade_context", grade_context_node)
    workflow.add_node("generate_answer", generate_answer_node)
    workflow.add_node("not_found", not_found_node)

    # 2. Set graph entry point
    workflow.set_entry_point("retrieve")

    # 3. Add direct edge from retrieval to context grading
    workflow.add_edge("retrieve", "grade_context")

    # 4. Add conditional branch post-grading
    workflow.add_conditional_edges(
        "grade_context",
        route_after_grading,
        {
            "generate_answer": "generate_answer",
            "not_found": "not_found"
        }
    )

    # 5. Terminal edges
    workflow.add_edge("generate_answer", END)
    workflow.add_edge("not_found", END)

    return workflow.compile()

# Global compiled graph instance
qa_graph = build_qa_graph()

def run_qa_pipeline(question: str) -> QAState:
    """
    Executes the compiled LangGraph workflow for a user question.
    Returns the final graph state containing answer, citations, and execution trace.
    """
    initial_state: QAState = {
        "question": question,
        "retrieved_chunks": [],
        "is_relevant": False,
        "answer": "",
        "citations": [],
        "trace": [],
        "loop_count": 0
    }

    final_state = qa_graph.invoke(initial_state)
    return final_state
