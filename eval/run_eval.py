import os
import sys
import json
import time
import logging
from pathlib import Path

# Add project root directory to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tabulate import tabulate
from src.graph.workflow import run_qa_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
TEST_CASES_PATH = BASE_DIR / "sample_test_cases.json"
RESULTS_OUTPUT_PATH = BASE_DIR / "eval" / "eval_results.json"

def run_pipeline_with_retry(question, max_retries=3, initial_delay=8.0):
    """Executes QA pipeline with retry logic for rate-limit exceptions."""
    for attempt in range(1, max_retries + 1):
        try:
            return run_qa_pipeline(question)
        except Exception as e:
            err_str = str(e).lower()
            if "429" in err_str or "resource_exhausted" in err_str or "rate" in err_str:
                wait_time = initial_delay * attempt
                logger.warning(f"Rate limit hit (429). Retrying in {wait_time}s (Attempt {attempt}/{max_retries})...")
                time.sleep(wait_time)
            else:
                raise e
    raise RuntimeError(f"Exceeded maximum retries ({max_retries}) due to rate limits.")

def evaluate_test_cases():
    """Runs all in-corpus and out-of-corpus test cases against the LangGraph engine."""
    if not TEST_CASES_PATH.exists():
        logger.error(f"Test cases file not found at {TEST_CASES_PATH}")
        return

    with open(TEST_CASES_PATH, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    logger.info(f"Loaded {len(test_cases)} test cases from {TEST_CASES_PATH.name}")

    results = []
    passed_count = 0

    for idx, item in enumerate(test_cases, start=1):
        q_id = item.get("id", f"Q{idx}")
        question = item["question"]
        expected_files = item.get("expected_source_files", [])
        is_in_corpus = (item.get("type") == "in_corpus")

        print(f"\n[{idx}/{len(test_cases)}] Testing Q_ID={q_id}: '{question}'...")

        try:
            res = run_pipeline_with_retry(question)
            answer = res.get("answer", "")
            citations = res.get("citations", [])
            cited_files = [c["source_file"] for c in citations]

            # Evaluation criteria
            citation_pass = True
            refusal_pass = True

            if is_in_corpus:
                # Check that expected source file appears in cited files
                if expected_files:
                    match_found = any(ef in cited_files for ef in expected_files)
                    citation_pass = match_found
                else:
                    citation_pass = len(citations) > 0
                is_passed = citation_pass and len(answer) > 20
            else:
                # Out of corpus test: expect zero citations and refusal text in answer
                refusal_pass = len(citations) == 0 and ("unable" in answer.lower() or "not" in answer.lower() or "cannot" in answer.lower())
                is_passed = refusal_pass

            if is_passed:
                passed_count += 1
                status_str = "PASS"
            else:
                status_str = "FAIL"

            results.append({
                "id": q_id,
                "question": question,
                "in_corpus": is_in_corpus,
                "expected_source_files": expected_files,
                "actual_cited_files": cited_files,
                "generated_answer": answer,
                "status": status_str,
                "trace_steps": len(res.get("trace", []))
            })

        except Exception as e:
            logger.error(f"Error evaluating test case {q_id}: {e}")
            results.append({
                "id": q_id,
                "question": question,
                "in_corpus": is_in_corpus,
                "status": "ERROR",
                "error": str(e)
            })

        # Paced delay between queries to respect Gemini API free-tier throughput
        time.sleep(1.5)

    # Summary table
    table_data = [
        [r["id"], r["question"][:40] + "...", "In-Corpus" if r["in_corpus"] else "Out-of-Corpus", r.get("actual_cited_files", []), r["status"]]
        for r in results
    ]

    print("\n" + "="*80)
    print("EVALUATION BENCHMARK RESULTS SUMMARY")
    print("="*80)
    print(tabulate(table_data, headers=["ID", "Question", "Category", "Citations", "Status"], tablefmt="grid"))
    print(f"\nTotal Test Cases: {len(results)} | Passed: {passed_count} | Pass Rate: {(passed_count/len(results))*100:.1f}%\n")

    # Save output to eval/eval_results.json
    RESULTS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "total_cases": len(results),
            "passed_cases": passed_count,
            "pass_rate": f"{(passed_count/len(results))*100:.1f}%",
            "details": results
        }, f, indent=2)

    logger.info(f"Full evaluation details written to {RESULTS_OUTPUT_PATH}")

if __name__ == "__main__":
    evaluate_test_cases()