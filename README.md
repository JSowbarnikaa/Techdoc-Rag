# TechDoc RAG: Domain-Specific RAG Assistant for Technical Support

TechDoc RAG is a plain-Python Retrieval-Augmented Generation (RAG) assistant built for technical support teams to query product manuals, troubleshooting guides, and runbooks with verifiable citations. It combines local SentenceTransformer embeddings (`all-MiniLM-L6-v2`) in persistent ChromaDB with in-memory BM25 keyword search fused via Reciprocal Rank Fusion (RRF), multi-turn follow-up query rewriting, a two-signal hallucination guard, and grounded answer generation via the Google Gemini SDK inside a thin Streamlit chat UI.

> **Note:** All sample documents in `data/sample/` (`netpulse_gateway_guide.md`, `orbitqueue_operations_manual.pdf`) and the test corpus (`pipelineforge_admin_guide.pdf`) are **synthetic** technical manuals created for development and evaluation.

---

## Features

- **Multi-format document ingestion (`ingest.py`)**: Parses `.pdf` (preserving 1-based page numbers), `.md`, and `.txt` files, cleans whitespace, warns safely on corrupt or scanned PDFs, and splits text near paragraph/sentence boundaries (`1000` chars, `200` overlap).
- **Hybrid retrieval (`retriever.py`)**: Combines semantic cosine vector search (`ChromaDB` on disk) with exact-identifier BM25 search (automatically rebuilt from Chroma on startup) using Reciprocal Rank Fusion (`k = 60`).
- **Two-signal refusal guardrail & no-drift prompting (`generator.py`)**: Blocks off-topic queries locally when both `vector_search` top-`k` similarity `< 0.25` (checked independently of hybrid fusion so adding new documents does not cause false-refusal regressions) and no identifier matches, enforces `[filename, p.X]` inline citations, prevents unrelated context drift, and supports optional Chain-of-Thought reasoning.
- **Conversational memory (`app.py`, `generator.py`)**: Maintains chat history in `st.session_state` and rewrites follow-up queries with Gemini only when prior history exists.
- **Offline retrieval benchmark (`eval.py`)**: Measures vector-only vs. hybrid keyword hit rates at `k = 1, 2, 4` with zero LLM calls and saves results to `eval/results.md`.

---

## Architecture

```text
  [1] Upload (.pdf / .md / .txt via app.py)
         |
         v
  [2] Chunk (ingest.py: clean whitespace, ~1000 chars / 200 overlap)
         |
         v
  [3] Embed & Store (retriever.py: all-MiniLM-L6-v2 -> ChromaDB + BM25)
         |
  [4] Question + History (app.py st.session_state)
         |
         v
  [5] Rewrite (generator.py: standalone query if history is non-empty)
         |
         v
  [6] Hybrid Search (Vector cosine + BM25 [a-z0-9_]+ -> RRF k=60)
         |
         v
  [7] Two-Signal Guard (vector_search best v_sim >= 0.25 OR has_identifier_match?)
         |                                      | (both False)
         v (passes)                             v
  [8] Prompt & Generate (Gemini SDK)       Refuse locally
         |
         v
  [9] Grounded Answer [filename, p.X] + Sources Expander
```

---

## Tech Stack

- **Python** 3.10+ (tested on 3.14.6)
- **UI**: Streamlit (`streamlit==1.61.1`)
- **Embeddings**: `sentence-transformers==6.3.0` (`all-MiniLM-L6-v2`, local)
- **Vector Store**: `chromadb==1.5.9` (persistent cosine space in `data/chroma_db`)
- **Keyword Search**: `rank-bm25==0.2.2`
- **PDF Parsing**: `pypdf==7.2.0`
- **LLM SDK**: `google-genai==3.7.0` (`genai.Client`)
- **Config**: `python-dotenv==1.2.4`

---

## Setup & Running the App

1. **Create and activate a virtual environment**:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   *(On macOS/Linux: `python -m venv .venv && source .venv/bin/activate`)*

2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure environment variables**:
   ```powershell
   copy .env.example .env
   ```
   Open `.env` and set your `GEMINI_API_KEY` (keep `GEMINI_MODEL=gemini-3.5-flash-lite` or set your preferred Gemini model).

4. **Launch the Streamlit assistant**:
   ```powershell
   streamlit run app.py
   ```
   Upload files from `data/sample/` in the sidebar, click **Index documents**, and start asking questions.

---

## Running Retrieval Evaluation (`eval.py`)

Ensure documents are indexed in `data/chroma_db`, then run the offline benchmark (zero LLM calls):

```powershell
python eval.py
```

This evaluates all 25 questions in [eval/questions.json](eval/questions.json), prints the comparison table and missed questions, and saves the full report to [eval/results.md](eval/results.md).

### Evaluation Results (`3` synthetic documents, `49` chunks)

| k | Vector-Only Hit Rate | Hybrid Hit Rate |
|---|---|---|
| k = 1 | 17/25 (68.0%) | 20/25 (80.0%) |
| k = 2 | 21/25 (84.0%) | 23/25 (92.0%) |
| k = 4 | 24/25 (96.0%) | 24/25 (96.0%) |

Hybrid beat vector-only at `k = 1` (`80%` vs `68%`) and `k = 2` (`92%` vs `84%`), and both tied at `k = 4` (`96%`). At `k = 1`, hybrid lost one question (token validity, `1800`) that vector-only got, before recovering it at `k = 2`. Because the 25 evaluation questions were written directly from the documents and contain many exact identifiers and numeric values, the benchmark naturally favors keyword search; the differences are small and not statistically proven. See [eval/results.md](eval/results.md) for the complete missed-question breakdown.

---

## Internship Week Mapping

| Internship Focus | Where It Lives in This Repo |
|---|---|
| **Week 4 — Embeddings & Vector DB** | `retriever.py` (`SentenceTransformer` local `all-MiniLM-L6-v2`, persistent `ChromaDB` cosine collection in `data/chroma_db`). |
| **Week 5 — RAG Pipeline** | `ingest.py` (boundary-aware `1000/200` chunking), `retriever.py` (hybrid Vector + BM25 + RRF), and `generator.py` (`build_prompt()` grounded `[filename, p.X]` citations). |
| **Week 6 — Chatbot with Memory** | `app.py` (`st.session_state["messages"]`) and `generator.py` (`rewrite_query()` resolving follow-ups using prior turns). |
| **Week 7 — Evaluation, Prompting & Hallucination Mitigation** | `eval.py` (`eval/questions.json` -> `eval/results.md`), two-signal threshold guard (`0.25` + `has_identifier_match()`), strict no-drift prompt rule, and Chain-of-Thought toggle. |
| **Week 8 — Deployment Practices** | `config.py`, `.env.example`, `.gitignore`, pinned `requirements.txt`, modular separation of UI vs. logic, and engineering documentation in `docs/EXPLAIN.md`. |

---

## Limitations

- **PDF tables and scanned PDFs**: `pypdf` cannot OCR scanned image PDFs (warns and skips) and may scramble complex table layouts.
- **Prompt injection inside documents**: Text inside uploaded files enters the prompt context directly without sanitization.
- **Small embedding model & vocabulary mismatch**: `all-MiniLM-L6-v2` misses synonymous terminology such as `"consumer"` vs. `"session"` (`"how long before a consumer is considered dead?"` misses at every `k`), and short natural queries (`0.26–0.38`) can score below adjacent-domain questions (`0.31–0.43`).
- **Crude evaluation metric**: Keyword hit rate does not verify final LLM answer faithfulness or citation accuracy.
- **Corpus-growth sensitivity (lesson learned)**: Adding a third document (`pipelineforge_admin_guide.pdf`) pushed `p3::c1` (`v_sim=0.2641`) out of the hybrid top 4 for `"what port do clients connect to?"`, dropping hybrid top-4 `v_sim` to `0.2147` and causing a false guard refusal even though `5870` stayed in the hybrid chunks (`p2::c0`). Decoupling the guard's `best_sim` check to read `vector_search` directly fixed this regression while still sending hybrid chunks to Gemini.
- **No authentication**: Intended as a local single-user prototype.

---

## Screenshots

![Main Interface](docs/screenshots/01_main_interface.png)
*Main Streamlit chat interface with 49 indexed chunks answering grounded technical support questions with inline `[filename, p.X]` citations.*

![Chain-of-Thought Reasoning](docs/screenshots/02_chain_of_thought.png)
*Chain-of-Thought toggle enabled, showing step-by-step evidence reasoning before answering `"what port do clients connect to?"` (`Port 5870`).*

![Sources Panel](docs/screenshots/03_sources_panel.png)
*Expanded `Sources` drawer displaying retrieval/generation timings, document page numbers, cosine similarity, RRF scores, and chunk previews.*

![Follow-Up Memory](docs/screenshots/04_follow_up_memory.png)
*Multi-turn conversation memory rewriting `"how do I fix it ?"` to resolve `"it"` from the prior `PF-E1042` turn.*

![Refusal Guard](docs/screenshots/05_refusal_guard.png)
*Two-layer refusal guardrail replying `"I could not find this in the documents."` for out-of-scope queries (`Italy` and `Jenkins`).*

![Evaluation Output](docs/screenshots/06_eval_output.png)
*Offline `python eval.py` benchmark comparing Vector-Only vs. Hybrid RRF hit rates at `k = 1, 2, 4` across 25 questions.*

---

## Deeper Reading

Start with [config.py](config.py), then read `ingest.py` -> `retriever.py` -> `generator.py` -> `app.py` -> `eval.py`. Full design notes, worked RRF math, and 10 viva Q&As are in [docs/EXPLAIN.md](docs/EXPLAIN.md).
