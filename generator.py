"""
WHAT:
    Orchestrates question answering with the Google Gemini SDK: rewrites
    follow-up questions using chat history, enforces the two-signal threshold
    guardrail, and generates grounded answers with source citations.

WHY:
    Separating LLM calls and refusal guardrails from the UI keeps business
    logic testable without Streamlit and reduces hallucinations by refusing to
    answer when neither semantic similarity nor exact identifier matching passes.

HOW:
    Reads GEMINI_API_KEY, GEMINI_MODEL, and SIMILARITY_THRESHOLD from config.py,
    queries retriever.py, and exposes ask() for app.py. Demonstrates Week 5
    (grounded RAG prompting) and Week 6 (conversational chatbot memory).
"""

import time
from google import genai

import config
import retriever

REFUSAL_MESSAGE = "I could not find this in the documents."


def has_identifier_match(query: str, chunks: list[dict]) -> bool:
    """
    Check if any identifier token (underscore, or letters+digits) in query matches chunks.

    Inputs:
        query (str): Search query string.
        chunks (list[dict]): Retrieved chunk dicts containing a 'text' field.
    Outputs:
        bool: True if at least one query identifier token appears in a chunk.
    Example:
        >>> chunks = [{"text": "Call flush_wal_to_disk() across 5 brokers."}]
        >>> has_identifier_match("how do I configure Kafka partitions with 5 brokers?", chunks)
        False
        >>> has_identifier_match("flush_wal_to_disk", chunks)
        True
        >>> has_identifier_match("v3", [{"text": "Upgrade to v3 safely."}])
        True
        >>> has_identifier_match("ERR_DISK_CORRUPT_999", chunks)
        False
    """
    # Step 1: Keep only true identifiers: tokens with '_' OR both letters and digits
    # (so plain numbers like '5' or '2026' never trigger a false identifier match).
    query_tokens = retriever.tokenize(query)
    identifiers = [
        tok
        for tok in query_tokens
        if "_" in tok or (any(c.isalpha() for c in tok) and any(c.isdigit() for c in tok))
    ]
    if not identifiers:
        return False

    # Step 2: Tokenize retrieved chunk texts into a set for fast exact token lookup.
    chunk_tokens = {
        tok
        for chunk in chunks
        for tok in retriever.tokenize(chunk.get("text", ""))
    }

    # Step 3: Return True if any query identifier token exists in the retrieved chunks.
    return any(ident in chunk_tokens for ident in identifiers)


def _format_history(history: list[dict] | None, max_turns: int = 6) -> str:
    """
    Format the most recent chat messages into plain-text 'Role: content' lines.

    Inputs:
        history (list[dict] | None): List of {'role': ..., 'content': ...} dicts.
        max_turns (int): Maximum number of recent messages to include.
    Outputs:
        str: Formatted conversation snippet, or empty string if no history.
    Example:
        >>> _format_history([{"role": "user", "content": "Hi"}])
        'User: Hi'
    """
    if not history:
        return ""
    recent = history[-max_turns:]
    lines = [
        f"{msg.get('role', 'user').capitalize()}: {msg.get('content', '').strip()}"
        for msg in recent
        if msg.get("content", "").strip()
    ]
    return "\n".join(lines)


def _validate_llm_config() -> str | None:
    """
    Verify that GEMINI_API_KEY and GEMINI_MODEL are configured in .env.

    Inputs:
        None. Reads config.GEMINI_API_KEY and config.GEMINI_MODEL.
    Outputs:
        str | None: Friendly error message if missing, else None.
    Example:
        >>> callable(_validate_llm_config)
        True
    """
    if not config.GEMINI_API_KEY:
        return "Missing GEMINI_API_KEY. Copy .env.example to .env and add your Gemini API key."
    if not config.GEMINI_MODEL:
        return "Missing GEMINI_MODEL. Set GEMINI_MODEL in your .env file (e.g., gemini-3.5-flash-lite)."
    return None


def _call_gemini(prompt: str) -> tuple[str | None, str | None, float]:
    """
    Send one prompt to Gemini via google-genai and handle key/rate-limit errors.

    Inputs:
        prompt (str): Full prompt string to send to the configured Gemini model.
    Outputs:
        tuple[str | None, str | None, float]: (response_text, error_message, seconds).
    Example:
        >>> text, err, secs = _call_gemini("hi")  # doctest: +SKIP
    """
    # Step 1: Fail fast with a clear message if credentials or model are unset.
    config_err = _validate_llm_config()
    if config_err is not None:
        return None, config_err, 0.0

    # Step 2: Call Gemini and translate rate-limit/auth errors into friendly text.
    start = time.perf_counter()
    try:
        client = genai.Client(api_key=config.GEMINI_API_KEY)
        response = client.models.generate_content(model=config.GEMINI_MODEL, contents=prompt)
        elapsed = time.perf_counter() - start
        text = (response.text or "").strip()
        return (text, None, elapsed) if text else (None, "Gemini returned an empty response.", elapsed)
    except Exception as exc:
        elapsed = time.perf_counter() - start
        msg = str(exc).lower()
        if any(tag in msg for tag in ("429", "resource_exhausted", "quota", "rate")):
            return None, "Gemini rate limit reached. Please wait a moment and try again.", elapsed
        if any(tag in msg for tag in ("api_key", "permission", "unauthorized", "401")):
            return None, "Invalid GEMINI_API_KEY. Check your .env file and try again.", elapsed
        return None, f"Gemini API request failed: {exc}", elapsed


def rewrite_query(question: str, history: list[dict] | None = None) -> str:
    """
    Turn a follow-up question into a standalone search query using chat history.

    Inputs:
        question (str): Latest user question.
        history (list[dict] | None): Previous chat turns.
    Outputs:
        str: Standalone query string (unchanged if history is empty).
    Example:
        >>> rewrite_query("What is OQ_SESSION_TIMEOUT_MS?", [])
        'What is OQ_SESSION_TIMEOUT_MS?'
    """
    # Step 1: Skip the LLM call completely when there is no prior chat context.
    history_text = _format_history(history, max_turns=4)
    if not history_text:
        return question

    # Step 2: Ask Gemini to resolve pronouns/references without answering the question.
    prompt = (
        "Rewrite the follow-up question into a concise standalone technical search query "
        "using the conversation history. Keep exact error codes, config keys, and function "
        "names unchanged. Return ONLY the rewritten query.\n\n"
        f"Conversation history:\n{history_text}\n\n"
        f"Follow-up question: {question}\n"
        "Standalone query:"
    )
    rewritten, err, _ = _call_gemini(prompt)
    return rewritten if (err is None and rewritten) else question


def build_prompt(
    question: str,
    chunks: list[dict],
    history: list[dict] | None = None,
    cot_mode: bool = False,
) -> str:
    """
    Construct a strictly grounded prompt with retrieved context and citation rules.

    Inputs:
        question (str): User question.
        chunks (list[dict]): Retrieved chunks with filename, page, and text.
        history (list[dict] | None): Recent conversation turns for continuity.
        cot_mode (bool): When True, instruct the model to reason step by step.
    Outputs:
        str: Complete prompt text ready for Gemini.
    Example:
        >>> p = build_prompt("Test?", [{"filename": "a.md", "page": 1, "text": "Info"}])
        >>> "[a.md, p.1]" in p
        True
    """
    # Step 1: Format each retrieved chunk with its exact citation label [filename, p.X].
    context_text = "\n\n---\n\n".join(
        f"[{c['filename']}, p.{c['page']}]\n{c['text']}" for c in chunks
    )
    history_text = _format_history(history, max_turns=6)

    # Step 2: Add strict grounding rules and optional Chain-of-Thought instructions.
    cot_line = (
        "Think through the evidence step by step in a short 'Reasoning:' section "
        "before giving your final 'Answer:'.\n"
        if cot_mode
        else ""
    )
    history_block = f"Recent conversation:\n{history_text}\n\n" if history_text else ""

    return (
        "You are a precise technical support assistant. Answer the user's question "
        "using ONLY the provided context snippets below.\n"
        "Rules:\n"
        "1. Cite every fact inline using the exact tag format [filename, p.X].\n"
        f'2. If the context does not contain enough information, reply exactly with: "{REFUSAL_MESSAGE}"\n'
        "3. Do not use outside knowledge or guess missing commands/values.\n"
        "4. Answer only what the question asks. Do not describe other errors, commands or topics from the context unless they are needed to answer.\n"
        f"{cot_line}\n{history_block}Context:\n{context_text}\n\n"
        f"Question: {question}\nAnswer:"
    )


def answer(
    question: str,
    chunks: list[dict],
    history: list[dict] | None = None,
    cot_mode: bool = False,
) -> tuple[str, float]:
    """
    Generate a grounded answer from retrieved chunks and return text + latency.

    Inputs:
        question (str): User question.
        chunks (list[dict]): Retrieved source chunks.
        history (list[dict] | None): Optional conversation history.
        cot_mode (bool): Enable step-by-step Chain-of-Thought instructions.
    Outputs:
        tuple[str, float]: (answer_or_error_text, generation_time_seconds).
    Example:
        >>> callable(answer)
        True
    """
    prompt = build_prompt(question, chunks, history=history, cot_mode=cot_mode)
    text, err, elapsed = _call_gemini(prompt)
    return (err, elapsed) if err is not None else (text or REFUSAL_MESSAGE, elapsed)


def _make_result(
    answer_text: str,
    sources: list[dict] | None = None,
    search_query: str = "",
    retrieval_time: float = 0.0,
    generation_time: float = 0.0,
    refused: bool = False,
    error: str | None = None,
) -> dict:
    """
    Package pipeline output into a consistent dictionary for the CLI and UI.

    Inputs:
        answer_text (str): Final assistant reply or friendly error message.
        sources (list[dict] | None): Retrieved chunks used for the reply.
        search_query (str): Rewritten standalone search query.
        retrieval_time (float): Retrieval duration in seconds.
        generation_time (float): LLM generation duration in seconds.
        refused (bool): True if the threshold guard blocked the LLM call.
        error (str | None): Non-None when a configuration or API error occurred.
    Outputs:
        dict: Standardized ask() response dictionary.
    Example:
        >>> _make_result("ok")["answer"]
        'ok'
    """
    return {
        "answer": answer_text,
        "sources": sources or [],
        "search_query": search_query,
        "retrieval_time": retrieval_time,
        "generation_time": generation_time,
        "refused": refused,
        "error": error,
    }


def ask(
    question: str,
    history: list[dict] | None = None,
    cot_mode: bool = False,
) -> dict:
    """
    Run the full RAG pipeline: rewrite, retrieve, guard, and generate answer.

    Inputs:
        question (str): Latest user question.
        history (list[dict] | None): Prior chat messages for follow-up context.
        cot_mode (bool): Whether to request step-by-step reasoning.
    Outputs:
        dict: Keys {answer, sources, search_query, retrieval_time,
                    generation_time, refused, error}.
    Example:
        >>> ask("")["refused"]
        True
    """
    clean_q = question.strip()
    if not clean_q:
        return _make_result("Please enter a question.", refused=True)

    # Step 1: Fail gracefully if no documents have been indexed yet.
    if retriever.index_count() == 0:
        msg = "The document index is empty. Please upload and index documents first."
        return _make_result(msg, search_query=clean_q, refused=True, error=msg)

    # Step 2: Turn follow-up questions into standalone search queries when history exists.
    if history:
        config_err = _validate_llm_config()
        if config_err is not None:
            return _make_result(config_err, search_query=clean_q, refused=True, error=config_err)
    search_query = rewrite_query(clean_q, history)

    # Step 3: Fetch hybrid chunks for the LLM and check vector_search separately for
    # the guard's similarity signal (so RRF rank shifts from new docs cannot hide
    # a strong vector match).
    t0 = time.perf_counter()
    chunks = retriever.hybrid_search(search_query, k=config.TOP_K)
    vec_hits = retriever.vector_search(search_query, k=config.TOP_K)
    retrieval_time = time.perf_counter() - t0
    best_sim = max((c.get("vector_similarity", 0.0) for c in vec_hits), default=0.0)
    if best_sim < config.SIMILARITY_THRESHOLD and not has_identifier_match(search_query, chunks):
        return _make_result(REFUSAL_MESSAGE, chunks, search_query, retrieval_time, refused=True)

    # Step 4: Generate a grounded answer with citations and friendly error handling.
    answer_text, gen_time = answer(clean_q, chunks, history=history, cot_mode=cot_mode)
    is_err = answer_text.startswith(("Missing ", "Invalid ", "Gemini "))
    return _make_result(
        answer_text, chunks, search_query, retrieval_time, gen_time, error=answer_text if is_err else None
    )
