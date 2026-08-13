import time
import logging
from typing import Dict, Any, List
from langchain_core.messages import SystemMessage, HumanMessage
from src.config import settings
from src.vectorstore import PineconeManager
from src.graph.state import QAState, Citation

logger = logging.getLogger(__name__)

def parse_response_text(content: Any) -> str:
    """Helper to cleanly extract text content from LLM response (handles str or list of parts)."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "".join([p.get("text", "") if isinstance(p, dict) else str(p) for p in content]).strip()
    return str(content).strip()

def get_llm():
    """Initializes the LLM based on provider configured in settings."""
    if settings.LLM_PROVIDER == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        model_name = settings.GEMINI_MODEL or "gemini-3.1-flash-lite"
        if model_name.startswith("models/"):
            model_name = model_name[len("models/"):]
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=settings.GEMINI_API_KEY,
            temperature=0.0
        )
    else:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=settings.OPENAI_MODEL,
            openai_api_key=settings.OPENAI_API_KEY,
            temperature=0.0
        )

def safe_invoke_llm(messages: list, max_retries: int = 3) -> Any:
    """Invokes LLM with retry logic for rate limits (429 RESOURCE_EXHAUSTED)."""
    llm = get_llm()
    for attempt in range(1, max_retries + 1):
        try:
            return llm.invoke(messages)
        except Exception as e:
            err_str = str(e).lower()
            if ("429" in err_str or "resource_exhausted" in err_str or "quota" in err_str) and attempt < max_retries:
                wait_secs = 12 * attempt
                logger.warning(f"Gemini free-tier rate limit (429) hit. Pausing {wait_secs}s before retry {attempt}/{max_retries}...")
                time.sleep(wait_secs)
            else:
                raise e

def retrieve_node(state: QAState) -> Dict[str, Any]:
    """Node 1: Retrieves top matching document chunks from Pinecone vector store."""
    question = state["question"]
    logger.info(f"[LangGraph:retrieve] Querying Pinecone for question: '{question}'")

    pm = PineconeManager()
    matches = pm.similarity_search(query=question, top_k=settings.TOP_K_RETRIEVAL)

    trace_msg = f"Node [retrieve]: Found {len(matches)} potential chunks from Pinecone."
    existing_trace = state.get("trace", [])
    
    return {
        "retrieved_chunks": matches,
        "trace": existing_trace + [trace_msg]
    }

def grade_context_node(state: QAState) -> Dict[str, Any]:
    """
    Node 2: Grades retrieved document chunks for relevance against the question.
    Determines whether context contains sufficient grounded evidence to answer.
    """
    question = state["question"]
    chunks = state.get("retrieved_chunks", [])
    current_loops = state.get("loop_count", 0) + 1

    if not chunks:
        trace_msg = f"Node [grade_context]: No chunks retrieved. Marking is_relevant=False."
        return {
            "is_relevant": False,
            "loop_count": current_loops,
            "trace": state.get("trace", []) + [trace_msg]
        }

    # Combined text context for LLM grading
    context_str = "\n\n".join([f"Source: {c['source_file']}\nText: {c['text']}" for c in chunks])

    system_prompt = (
        "You are an evaluator assessing if a set of document snippets contains enough info "
        "to answer a specific question. Reply with ONLY 'YES' if the snippets contain facts "
        "to directly or partially answer the question. Reply with ONLY 'NO' if the question "
        "cannot be answered from the provided snippets or asks about completely unmentioned facts/entities."
    )
    user_prompt = f"Question: {question}\n\nRetrieved Snippets:\n{context_str}\n\nCan this question be answered using the snippets? (YES/NO):"

    response = safe_invoke_llm([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
    eval_text = parse_response_text(response.content).upper()

    # Also check similarity score threshold (cosine similarity >= 0.35)
    max_score = max([c.get("score", 0.0) for c in chunks]) if chunks else 0.0
    is_relevant = ("YES" in eval_text) and (max_score >= 0.35)

    trace_msg = f"Node [grade_context]: Graded relevance = {is_relevant} (LLM evaluation: '{eval_text}', top similarity score: {max_score:.4f}, loop={current_loops})."

    return {
        "is_relevant": is_relevant,
        "loop_count": current_loops,
        "trace": state.get("trace", []) + [trace_msg]
    }

def generate_answer_node(state: QAState) -> Dict[str, Any]:
    """Node 3: Generates a grounded answer with precise source file citations."""
    question = state["question"]
    chunks = state.get("retrieved_chunks", [])

    context_blocks = []
    used_files = set()
    citations: List[Citation] = []

    for c in chunks:
        source = c["source_file"]
        snippet = c["text"]
        context_blocks.append(f"Document [{source}]:\n{snippet}")
        if source not in used_files:
            used_files.add(source)
            citations.append({
                "source_file": source,
                "snippet": snippet[:150] + "..." if len(snippet) > 150 else snippet
            })

    context_str = "\n\n".join(context_blocks)

    system_prompt = (
        "You are a precise legal AI assistant. Answer the question strictly using ONLY the provided document context. "
        "Do NOT invent facts, infer unmentioned claims, or use external knowledge. "
        "If a specific detail is stated, highlight it accurately. Keep your response clear, concise, and direct."
    )
    user_prompt = f"Context Documents:\n{context_str}\n\nQuestion: {question}\n\nAnswer:"

    response = safe_invoke_llm([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
    answer_text = parse_response_text(response.content)

    trace_msg = f"Node [generate_answer]: Answer successfully generated with {len(citations)} document citation(s)."

    return {
        "answer": answer_text,
        "citations": citations,
        "trace": state.get("trace", []) + [trace_msg]
    }

def not_found_node(state: QAState) -> Dict[str, Any]:
    """Node 4: Handles out-of-corpus or unanswerable questions with a clear refusal."""
    refusal_msg = "I am unable to answer this question based on the provided document corpus as no relevant facts were found."
    trace_msg = "Node [not_found]: Out-of-corpus query or insufficient context. Returning refusal message without citations."

    return {
        "answer": refusal_msg,
        "citations": [],
        "trace": state.get("trace", []) + [trace_msg]
    }
