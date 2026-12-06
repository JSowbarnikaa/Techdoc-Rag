"""
WHAT:
    Provides the Streamlit web interface for TechDoc RAG, including document
    upload, index management, Chain-of-Thought toggle, chat history, and
    expandable source citations.

WHY:
    A thin UI layer delegates all chunking, retrieval, and prompting to the
    backend modules so the application logic stays clean, modular, and easy to
    test independently.

HOW:
    Imports settings from config.py, triggers ingestion and indexing via
    ingest.py and retriever.py, and sends user questions to ask() in
    generator.py. Ties together Weeks 4-7 in one user-facing assistant.
"""

from pathlib import Path
import tempfile
import warnings
import streamlit as st

import generator
import ingest
import retriever


def init_session_state() -> None:
    """
    Initialize Streamlit session state storage for multi-turn chat history.

    Inputs:
        None. Updates st.session_state in place.
    Outputs:
        None.
    Example:
        >>> callable(init_session_state)
        True
    """
    if "messages" not in st.session_state:
        st.session_state["messages"] = []


def index_uploaded_files(uploaded_files: list) -> tuple[int, int, list[str]]:
    """
    Save uploaded Streamlit files temporarily, chunk them, and index them.

    Inputs:
        uploaded_files (list): List of Streamlit UploadedFile objects.
    Outputs:
        tuple[int, int, list[str]]: (files_processed, chunks_indexed, warnings).
    Example:
        >>> index_uploaded_files([])
        (0, 0, [])
    """
    if not uploaded_files:
        return 0, 0, []

    # Step 1: Write uploaded bytes to a temporary folder so ingest_file() can read them.
    all_chunks: list[dict] = []
    warn_messages: list[str] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for uploaded in uploaded_files:
                safe_name = Path(uploaded.name).name
                tmp_path = Path(tmp_dir) / safe_name
                tmp_path.write_bytes(uploaded.getvalue())
                all_chunks.extend(ingest.ingest_file(tmp_path))
            warn_messages = [str(w.message) for w in caught]

    # Step 2: Embed and store all extracted chunks via retriever.py.
    indexed = retriever.index_chunks(all_chunks)
    return len(uploaded_files), indexed, warn_messages


def render_sidebar() -> bool:
    """
    Render document upload, indexing controls, and reasoning options in sidebar.

    Inputs:
        None.
    Outputs:
        bool: Current value of the Chain-of-Thought toggle.
    Example:
        >>> callable(render_sidebar)
        True
    """
    with st.sidebar:
        st.header("Knowledge Base")

        # Step 1: Upload and index .pdf, .md, or .txt support files.
        uploaded_files = st.file_uploader(
            "Upload technical docs",
            type=["pdf", "md", "txt"],
            accept_multiple_files=True,
        )
        if st.button("Index documents", use_container_width=True):
            if not uploaded_files:
                st.warning("Please select at least one file first.")
            else:
                with st.spinner("Chunking, embedding, and indexing..."):
                    n_files, n_chunks, warns = index_uploaded_files(uploaded_files)
                st.success(f"Indexed {n_chunks} chunks from {n_files} file(s).")
                for msg in warns:
                    st.warning(msg)

        # Step 2: Show live chunk count, Chain-of-Thought toggle, and clear button.
        st.metric("Indexed chunks", retriever.index_count())
        cot_mode = st.toggle("Chain-of-Thought reasoning", value=False)
        if st.button("Clear index", use_container_width=True):
            retriever.clear_index()
            st.success("Index cleared.")
            st.rerun()

    return cot_mode


def render_sources(message: dict) -> None:
    """
    Display retrieved source chunks and retrieval/generation timings in an expander.

    Inputs:
        message (dict): Assistant message dictionary containing sources and timings.
    Outputs:
        None.
    Example:
        >>> callable(render_sources)
        True
    """
    if "retrieval_time" not in message:
        return

    with st.expander("Sources"):
        # Step 1: Show retrieval and LLM generation timings at the top of the drawer.
        r_time = message.get("retrieval_time", 0.0)
        g_time = message.get("generation_time", 0.0)
        st.caption(f"Retrieval time: {r_time:.3f}s | Generation time: {g_time:.3f}s")

        # Step 2: Render each retrieved chunk's metadata, scores, and short preview.
        sources = message.get("sources") or []
        if not sources:
            st.write("No source chunks retrieved.")
            return

        for chunk in sources:
            sim = chunk.get("vector_similarity", 0.0)
            rrf = chunk.get("rrf_score", 0.0)
            preview = chunk.get("text", "")[:280].replace("\n", " ")
            st.markdown(
                f"**{chunk.get('filename', 'unknown')}** (p.{chunk.get('page', 1)}) — "
                f"vector similarity: `{sim:.4f}` | RRF score: `{rrf:.4f}`"
            )
            st.caption(f"{preview}...")


def render_chat_history() -> None:
    """
    Render all prior user and assistant messages stored in st.session_state.

    Inputs:
        None.
    Outputs:
        None.
    Example:
        >>> callable(render_chat_history)
        True
    """
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            # Use a standard if/else statement (not a one-line ternary expression)
            # so Streamlit magic does not print the returned DeltaGenerator object.
            if msg.get("error"):
                st.error(msg["error"])
            else:
                st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_sources(msg)


def handle_chat_turn(prompt: str, cot_mode: bool) -> None:
    """
    Process one user question through generator.ask() and update chat history.

    Inputs:
        prompt (str): New user question typed in st.chat_input.
        cot_mode (bool): Whether Chain-of-Thought reasoning is enabled.
    Outputs:
        None. Appends user and assistant turns to st.session_state["messages"].
    Example:
        >>> callable(handle_chat_turn)
        True
    """
    # Step 1: Snapshot prior chat history before appending the new question so
    # Turn 1 passes [] to rewrite_query() and skips an extra LLM call.
    prior_history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state["messages"]
    ]
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Step 2: Run the RAG pipeline, render the reply (using if/else to avoid
    # Streamlit magic printing DeltaGenerator objects), and save the turn.
    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            result = generator.ask(prompt, history=prior_history, cot_mode=cot_mode)
        if result["error"]:
            st.error(result["error"])
        else:
            st.markdown(result["answer"])
        assistant_msg = {
            "role": "assistant", "content": result["answer"], "error": result["error"],
            "sources": result["sources"], "retrieval_time": result["retrieval_time"],
            "generation_time": result["generation_time"],
        }
        render_sources(assistant_msg)
    st.session_state["messages"].append(assistant_msg)


def main() -> None:
    """
    Run the TechDoc RAG Streamlit application.

    Inputs:
        None.
    Outputs:
        None.
    Example:
        >>> callable(main)
        True
    """
    st.set_page_config(page_title="TechDoc RAG", page_icon="📘", layout="wide")
    st.title("TechDoc RAG")
    st.caption("Domain-specific technical support assistant with hybrid search and grounded citations.")

    # Step 1: Set up chat memory, sidebar controls, and display existing messages.
    init_session_state()
    cot_mode = render_sidebar()
    render_chat_history()

    # Step 2: Handle a new question when the user submits the chat input box.
    if prompt := st.chat_input("Ask a question about your technical docs..."):
        handle_chat_turn(prompt, cot_mode)


if __name__ == "__main__":
    main()
