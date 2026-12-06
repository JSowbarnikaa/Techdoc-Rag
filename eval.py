"""
WHAT:
    Runs an offline retrieval evaluation script comparing vector-only search
    against hybrid (vector + BM25) search using keyword hit rate over a saved
    question set.

WHY:
    Measuring retrieval separately from LLM generation isolates whether wrong
    answers are caused by missing context, and provides concrete numbers for
    deciding when hybrid search helps or trails vector-only search.

HOW:
    Reads EVAL_QUESTIONS_PATH and EVAL_RESULTS_PATH from config.py, calls
    vector_search and hybrid_search in retriever.py (zero LLM calls), prints
    results, and saves the markdown report to eval/results.md. Demonstrates
    Week 7 (RAG evaluation).
"""

import json
from pathlib import Path

import config
import retriever


def normalize_text(text: str) -> str:
    """
    Lowercase text and collapse all whitespace/newlines into single spaces.

    Inputs:
        text (str): Chunk text or expected keyword string.
    Outputs:
        str: Normalized lowercase single-spaced string.
    Example:
        >>> normalize_text("Two\\n  Different   People")
        'two different people'
    """
    return " ".join(text.lower().split())


def load_questions(path: Path = config.EVAL_QUESTIONS_PATH) -> list[dict]:
    """
    Load evaluation question-keyword pairs from a JSON file.

    Inputs:
        path (Path): Path to the JSON question file.
    Outputs:
        list[dict]: List of {'question': str, 'expected_keyword': str} dicts.
    Example:
        >>> isinstance(load_questions(), list)
        True
    """
    raw = path.read_text(encoding="utf-8")
    return json.loads(raw)


def is_hit(chunks: list[dict], expected_keyword: str) -> bool:
    """
    Return True if expected_keyword appears in any retrieved chunk after normalization.

    Inputs:
        chunks (list[dict]): Top-k retrieved chunk dictionaries.
        expected_keyword (str): Substring expected in a relevant chunk.
    Outputs:
        bool: True if at least one chunk contains the normalized keyword.
    Example:
        >>> is_hit([{"text": "Default timeout is\\n15000 ms."}], "15000")
        True
        >>> is_hit([{"text": "Unrelated text"}], "15000")
        False
    """
    needle = normalize_text(expected_keyword)
    if not needle:
        return False
    return any(needle in normalize_text(chunk.get("text", "")) for chunk in chunks)


def evaluate_k(questions: list[dict], k: int) -> dict:
    """
    Evaluate vector-only and hybrid retrieval hit rates at a single cutoff k.

    Inputs:
        questions (list[dict]): Evaluation items with question and expected_keyword.
        k (int): Number of top retrieved chunks to inspect.
    Outputs:
        dict: Counts and missed-question lists for both retrieval methods.
    Example:
        >>> callable(evaluate_k)
        True
    """
    vec_hits = 0
    hyb_hits = 0
    vec_missed: list[dict] = []
    hyb_missed: list[dict] = []

    # Step 1: Run both retrievers independently on each evaluation question.
    for item in questions:
        q = item["question"]
        kw = item["expected_keyword"]

        if is_hit(retriever.vector_search(q, k=k), kw):
            vec_hits += 1
        else:
            vec_missed.append(item)

        if is_hit(retriever.hybrid_search(q, k=k), kw):
            hyb_hits += 1
        else:
            hyb_missed.append(item)

    return {
        "k": k,
        "total": len(questions),
        "vec_hits": vec_hits,
        "hyb_hits": hyb_hits,
        "vec_missed": vec_missed,
        "hyb_missed": hyb_missed,
    }


def _format_rate(hits: int, total: int) -> str:
    """
    Format a hit count and total as 'x/N (pct%)'.

    Inputs:
        hits (int): Number of matched questions.
        total (int): Total number of questions.
    Outputs:
        str: Formatted hit rate string.
    Example:
        >>> _format_rate(20, 25)
        '20/25 (80.0%)'
    """
    pct = (hits / total * 100.0) if total else 0.0
    return f"{hits}/{total} ({pct:.1f}%)"


def _format_missed_section(label: str, missed: list[dict]) -> list[str]:
    """
    Format missed questions under a markdown subheading.

    Inputs:
        label (str): Section heading label (e.g., 'Vector-Only missed at k=1').
        missed (list[dict]): Question dicts missed by that method.
    Outputs:
        list[str]: Markdown lines for this missed-question list.
    Example:
        >>> _format_missed_section("Test", [])
        ['### Test (0)', '- None']
    """
    lines = [f"### {label} ({len(missed)})"]
    if not missed:
        lines.append("- None")
        return lines
    for item in missed:
        lines.append(f"- {item['question']} *(expected: `{item['expected_keyword']}`)*")
    return lines


def _build_report_header(doc_count: int, chunk_count: int) -> list[str]:
    """
    Build the title, reader guide, and table header for the evaluation report.

    Inputs:
        doc_count (int): Number of distinct documents in ChromaDB.
        chunk_count (int): Total number of indexed chunks in ChromaDB.
    Outputs:
        list[str]: Markdown header lines preceding table rows.
    Example:
        >>> _build_report_header(3, 49)[0]
        '# Retrieval Evaluation Results'
    """
    return [
        "# Retrieval Evaluation Results",
        "",
        "## How to Read This",
        (
            "This offline benchmark measures retrieval quality without calling any LLM. "
            "For each question in `eval/questions.json`, a **hit** means the `expected_keyword` "
            "appears (case-insensitively, with whitespace/newlines collapsed) in at least one of "
            "the top-`k` retrieved chunks. Higher hit rates mean the generator receives the right "
            f"evidence more often. **Corpus:** {doc_count} documents, {chunk_count} chunks."
        ),
        "",
        "| k | Vector-Only Hit Rate | Hybrid Hit Rate |",
        "|---|---|---|",
    ]


def format_report(results_by_k: list[dict], doc_count: int, chunk_count: int) -> str:
    """
    Build the complete markdown evaluation report from per-k evaluation metrics.

    Inputs:
        results_by_k (list[dict]): Output dicts from evaluate_k for k=1, 2, 4.
        doc_count (int): Number of distinct documents in ChromaDB.
        chunk_count (int): Total number of indexed chunks in ChromaDB.
    Outputs:
        str: Markdown report ready to print and save to eval/results.md.
    Example:
        >>> callable(format_report)
        True
    """
    # Step 1: Start with the title, 'How to Read This' note, and table header.
    lines = _build_report_header(doc_count, chunk_count)

    # Step 2: Add the summary rows for k = 1, 2, 4.
    for res in results_by_k:
        total = res["total"]
        lines.append(
            f"| k = {res['k']} | {_format_rate(res['vec_hits'], total)} | "
            f"{_format_rate(res['hyb_hits'], total)} |"
        )

    # Step 3: List exact missed questions at k=1 and k=4 for transparency.
    lines.extend(["", "## Missed Questions (k = 1 and k = 4)", ""])
    for res in results_by_k:
        if res["k"] in (1, 4):
            lines.extend(_format_missed_section(f"Vector-Only missed at k = {res['k']}", res["vec_missed"]))
            lines.append("")
            lines.extend(_format_missed_section(f"Hybrid missed at k = {res['k']}", res["hyb_missed"]))
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _corpus_doc_count() -> int:
    """
    Count unique document filenames currently indexed in ChromaDB.

    Inputs:
        None. Reads metadata from retriever.get_collection().
    Outputs:
        int: Count of distinct filenames stored in ChromaDB.
    Example:
        >>> callable(_corpus_doc_count)
        True
    """
    stored = retriever.get_collection().get(include=["metadatas"])
    metas = stored.get("metadatas") or []
    return len({m.get("filename", "") for m in metas if m.get("filename")})


def run_evaluation() -> str:
    """
    Run retrieval evaluation across k=1, 2, 4, print results, and save eval/results.md.

    Inputs:
        None. Uses config.EVAL_QUESTIONS_PATH and config.EVAL_RESULTS_PATH.
    Outputs:
        str: Generated markdown report text (empty string if index is empty).
    Example:
        >>> callable(run_evaluation)
        True
    """
    chunk_count = retriever.index_count()
    if chunk_count == 0:
        print("Index is empty. Index documents first before running eval.py.")
        return ""

    # Step 1: Load questions and evaluate both retrievers at k=1, 2, 4.
    questions = load_questions()
    results_by_k = [evaluate_k(questions, k) for k in (1, 2, 4)]

    # Step 2: Format the report, save to eval/results.md, and print to stdout.
    report = format_report(results_by_k, _corpus_doc_count(), chunk_count)
    config.EVAL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.EVAL_RESULTS_PATH.write_text(report, encoding="utf-8")
    print(report)
    return report


if __name__ == "__main__":
    run_evaluation()
