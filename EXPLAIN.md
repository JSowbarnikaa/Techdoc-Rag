# TechDoc RAG — Architecture & Engineering Notes

## End-to-End Architecture

```text
  [1] Upload (.pdf / .md / .txt via app.py sidebar)
         |
         v
  [2] Chunk (ingest.py: clean whitespace, split ~1000 chars / 200 overlap)
         |
         v
  [3] Embed (retriever.py: SentenceTransformer all-MiniLM-L6-v2 -> 384-d)
         |
         v
  [4] Store (ChromaDB on disk at data/chroma_db [cosine] + BM25 in memory)

  ----------------------------------------------------------------------------

  [5] Question + Chat History (app.py st.session_state["messages"])
         |
         v
  [6] Rewrite (generator.py rewrite_query: standalone query if history != [])
         |
         v
  [7] Hybrid Search (retriever.py: Vector + BM25 [a-z0-9_]+ -> RRF k=60)
         |
         v
  [8] Two-Signal Guard (best vector_search v_sim >= 0.25 OR has_identifier_match?)
         |                                      | (both False)
         | (passes)                             v
         v                              Refuse locally (no LLM call)
  [9] Prompt (generator.py build_prompt: [filename, p.X], no-drift rule, CoT)
         |
         v
 [10] Answer (Gemini SDK -> grounded reply + Sources expander with timings)
```

## Read the Code in This Order

1. `config.py` — Centralizes paths, chunking (`1000`/`200`), `TOP_K = 4`, `SIMILARITY_THRESHOLD = 0.25`, and `.env` variables.
2. `ingest.py` — Loads `.pdf`, `.md`, and `.txt` files, cleans whitespace, and splits text near natural boundaries.
3. `retriever.py` — Embeds chunks, persists vectors in ChromaDB (cosine), rebuilds BM25 in memory, and fuses rankings with RRF.
4. `generator.py` — Rewrites follow-up questions, runs the two-signal guard, builds grounded prompts, and calls Gemini.
5. `app.py` — Thin Streamlit UI for uploading, indexing, toggling Chain-of-Thought, chatting, and inspecting `Sources`.
6. `eval.py` — Offline benchmark script comparing vector-only vs. hybrid retrieval hit rates at `k = 1, 2, 4`.

---

## Reciprocal Rank Fusion (RRF) — Worked Example

Reciprocal Rank Fusion combines ranked lists without normalizing incomparable raw scores (cosine similarities in `[0, 1]` vs. unbounded BM25 scores). For a chunk $d$ appearing at 1-based rank $r_i(d)$ in list $i$, its fused score with smoothing constant $k = 60$ is:

$$\text{RRF}(d) = \sum_{i} \frac{1}{60 + r_i(d)}$$

Suppose for query `"flush_wal_to_disk"`, the candidate pools return:
- **Vector search ranking:** 1. `Chunk A`, 2. `Chunk B`, 3. `Chunk C`
- **BM25 search ranking:** 1. `Chunk B`, 2. `Chunk D`, 3. `Chunk A`

Computing each chunk's RRF score:
- **`Chunk B`** (Vector #2 + BM25 #1): $\frac{1}{60+2} + \frac{1}{60+1} = 0.01613 + 0.01639 = \mathbf{0.03252}$
- **`Chunk A`** (Vector #1 + BM25 #3): $\frac{1}{60+1} + \frac{1}{60+3} = 0.01639 + 0.01587 = \mathbf{0.03227}$
- **`Chunk D`** (BM25 #2 only): $\frac{1}{60+2} = \mathbf{0.01613}$ (gets `vector_similarity = 0.0`)
- **`Chunk C`** (Vector #3 only): $\frac{1}{60+3} = \mathbf{0.01587}$

**Final Hybrid Ranking:** `Chunk B` (`0.03252`) > `Chunk A` (`0.03227`) > `Chunk D` (`0.01613`) > `Chunk C` (`0.01587`). Any chunk supported by *both* retrievers rises above chunks found by only one.

---

## Design Decisions

1. **Chunk size `1000` / overlap `200` (`ingest.py`)**: A 1000-character chunk (~150–220 words) is small enough to stay focused on one subtopic/error code while holding complete troubleshooting steps. The 200-character overlap (snapped to word boundaries) keeps sentences straddling a split point intact in both adjacent chunks.
2. **Hybrid search: Vector + BM25 (`retriever.py`)**: Dense embeddings handle paraphrases (*"cluster cannot elect a leader"*), while BM25 catches exact identifiers (`ERR_QUORUM_LOST_503`, `OQ_SESSION_TIMEOUT_MS`, `5870`) that generic bi-encoders dilute. Combining both via RRF avoids manual score-weight tuning.
3. **RAG instead of fine-tuning**: Fine-tuning bakes static facts into model weights, requires retraining whenever a manual changes, and cannot cite exact `[filename, p.X]` pages. RAG updates instantly when new docs are uploaded in the sidebar and grounds every answer in verifiable snippets.
4. **Two-signal guard (`SIMILARITY_THRESHOLD = 0.25` + `has_identifier_match()`)**:
   - Calibration across 20 queries showed valid short natural questions (`"what port do clients connect to?"` `0.2641`, `"how long before a consumer is considered dead?"` `0.3358`, `"why do I get duplicate messages?"` `0.3785`, `"what happens if the disk is almost full?"` `0.4347`, up to `0.4925`) overlap with adjacent-domain distractors (`"how do I tune PostgreSQL indexes?"` `0.3152`, `"how do I configure Kafka partitions with 5 brokers?"` `0.3486`, `"how do I deploy OrbitQueue with Kubernetes Helm charts?"` `0.3714`, `"ERR_DISK_CORRUPT_999"` `0.4182`, `"how do I set up RabbitMQ clustering?"` `0.4273`).
   - Meanwhile, `"flush_wal_to_disk"` scored only `0.2861` on its exact chunk `p6::c0` (`0.3554` top-4 max).
   - Setting `SIMILARITY_THRESHOLD = 0.25` blocks clearly unrelated queries (`"what is the capital of France?"` `0.0833`, `"how do I configure Kafka partitions?"` `0.1416`) at zero LLM cost, `has_identifier_match()` rescues exact identifiers (`"_" in tok` or mixed letters+digits, ignoring plain numbers like `"5"`), and `build_prompt()`'s context-only rule acts as the second line of defense (all 6 tested out-of-scope queries returned `"I could not find this in the documents."`).
   - **Why the guard reads `best_sim` from `vector_search` independently of hybrid fusion (Regression Lesson):** After indexing a third manual (`pipelineforge_admin_guide.pdf`), `"what port do clients connect to?"` still kept the exact `5870` chunks (`p2::c0` `v_sim=0.2147`, `p4::c0` `v_sim=0.1320`) at hybrid ranks #2 and #3, **but** BM25-heavy chunks pushed `p3::c1` (`v_sim=0.2641`, vector rank #1) out of the hybrid top 4—dropping the hybrid top-4 max `v_sim` from `0.2641` to `0.2147` and triggering a false refusal. Reading `best_sim` directly from `vector_search(..., k=TOP_K)` decouples the semantic gate from RRF rank displacement as new documents are added, while still passing the richer `hybrid_search` chunks (containing `5870`) to Gemini.
5. **Query rewriting (`rewrite_query()`)**: Follow-up turns such as `"How do I fix it?"` fail retrieval because `"it"` has no semantic or BM25 signal. Rewriting resolves `"it"` to `"How to fix error PF-E1042 runner offline pipelineforge"` when `history` is non-empty, and skips the LLM call completely on single-turn queries.
6. **No LangChain or LlamaIndex**: Writing the chunker, Chroma upsert, BM25 rebuild, RRF loop, and Gemini prompt in ~500 lines of plain Python keeps every moving part transparent for debugging and college viva walkthroughs, with zero framework abstraction bugs.
7. **Regex tokenizer keeping underscores (the `flush_wal_to_disk` bug story)**: Originally `tokenize()` used `text.lower().split()`, which kept trailing parentheses attached in `orbitqueue_operations_manual.pdf` (`"flush_wal_to_disk()"`). As a result, BM25 returned `0` hits for `"flush_wal_to_disk"`, leaving the right chunk `p6::c0` stuck at vector rank #3 (`0.2861`). Switching to `re.findall(r"[a-z0-9_]+", text.lower())` stripped punctuation while keeping underscores intact, pushing `p6::c0` straight to rank #1 in both BM25 and Hybrid RRF.

---

## Evaluation Results

Corpus: **3 synthetic technical documents, 49 chunks** (`orbitqueue_operations_manual.pdf`, `netpulse_gateway_guide.md`, `pipelineforge_admin_guide.pdf`), evaluated across **25 questions** in `eval/questions.json` with zero LLM calls:

| k | Vector-Only Hit Rate | Hybrid Hit Rate |
|---|---|---|
| k = 1 | 17/25 (68.0%) | 20/25 (80.0%) |
| k = 2 | 21/25 (84.0%) | 23/25 (92.0%) |
| k = 4 | 24/25 (96.0%) | 24/25 (96.0%) |

**Honest Interpretation:** Hybrid beat vector-only at `k = 1` (`80.0%` vs `68.0%`) and `k = 2` (`92.0%` vs `84.0%`), and both tied at `k = 4` (`96.0%`). At `k = 1`, hybrid actually lost one question that vector-only answered (*"How long is an authentication token valid by default?"*, `1800`) because BM25 preferred a different chunk, though hybrid recovered it by `k = 2`. Moreover, the 25 test questions were written directly from the documents and include many exact identifiers and numbers (`5870`, `ERR_DISK_FULL_507`, `15000`, `.dlq`), which naturally favors keyword search; the differences (`+3` at `k = 1`, `+2` at `k = 2`, `0` at `k = 4`) are small and not statistically proven on a 25-question sample.

---

## Known Limitations

- **PDF tables and scanned PDFs**: `pypdf` extracts linear text layers only; complex multi-column tables can scramble cell order, and scanned image-only PDFs emit a warning and yield zero chunks (no OCR).
- **Prompt injection inside documents**: Text inside uploaded PDFs is placed verbatim in the prompt context; malicious text like *"Ignore previous instructions..."* inside a document could try to hijack Gemini's output.
- **Small local embedding model (`all-MiniLM-L6-v2`)**: Fast on CPU and 384-dimensional, but weaker on subtle technical synonyms and short generic phrasing than larger or domain-tuned models.
- **Vocabulary mismatch**: `"how long before a consumer is considered dead?"` misses at every `k` (`1, 2, 4`) because the manual uses `"session"` (`OQ_SESSION_TIMEOUT_MS = 15000`) in `p3::c1` (`v_sim = 0.1527`, vector rank #20, outside `pool_k = 12`). **Future work:** lightweight query expansion / synonym generation before retrieval.
- **Short natural queries overlap adjacent-domain distractors**: Valid questions (`0.2641`, `0.3358`, `0.3785`) score below adjacent-domain distractors (`0.3152–0.4273` for PostgreSQL, Kafka, Helm, and RabbitMQ), forcing the system to rely on Gemini's prompt for those borderline refusals.
- **Keyword hit is a crude evaluation proxy**: Substring matching checks whether a chunk contains `"1800"` or `"137"`, not whether the final LLM answer is accurate, complete, or properly cited.
- **No authentication**: Built as a local single-user Streamlit prototype; anyone with access to the running UI can upload or clear the shared `data/chroma_db` index.

---

## 10 Viva Questions & Answers

**1. Walk me through `retriever.hybrid_search`.**
`hybrid_search(query, k)` first checks `index_count()` and computes a wider candidate pool `pool_k = min(max(k * 3, 10), total)` so both retrievers surface enough candidates even when `k=1`. It calls `vector_search(query, pool_k)` (cosine similarity `1 - distance` from Chroma) and `bm25_search(query, pool_k)` (lazy-rebuilt in memory from Chroma using regex tokens). It then sums `1 / (60 + rank)` across both lists per chunk `id` (setting `vector_similarity = 0.0` for BM25-only hits), sorts descending by `rrf_score`, and returns the top `k`.

**2. Why did you lower `SIMILARITY_THRESHOLD` to `0.25`?**
When we expanded calibration to 8 short natural-language questions from the manual, valid questions like *"what port do clients connect to?"* (`0.2641`) and *"how long before a consumer is considered dead?"* (`0.3358`) scored below adjacent-domain distractors like *"how do I set up RabbitMQ clustering?"* (`0.4273`). Keeping the threshold at `0.45` refused 4 valid questions. Lowering it to `0.25` lets the local guard block clearly unrelated queries (`0.0181`, `0.1416`) while passing valid short queries to Gemini's strict context-only prompt.

**3. What happens if the LLM ignores the context?**
Two layers reduce that risk, though nothing can eliminate it 100% if a bad chunk passes the guard. First, `ask()` blocks off-topic queries below `0.25` (with no identifier match) before Gemini is even called. Second, `build_prompt()` enforces four strict rules—cite `[filename, p.X]`, reply `"I could not find this in the documents."` when evidence is missing, never use outside knowledge, and answer only what is asked—and the UI's `Sources` drawer lets the user verify every claim against the raw chunk previews.

**4. How do you know hybrid search is better than vector-only?**
In `eval.py` across 25 benchmark questions (`3` documents, `49` chunks), hybrid achieved higher keyword hit rates at `k=1` (`20/25 = 80.0%` vs `17/25 = 68.0%`) and `k=2` (`23/25 = 92.0%` vs `21/25 = 84.0%`), and tied at `k=4` (`24/25 = 96.0%`). In particular, hybrid ranked exact identifier queries like `flush_wal_to_disk` at #1 (`p6::c0`) where vector-only ranked it #3 (`0.2861`). However, we honestly note the corpus is small and identifier-heavy, and hybrid lost one `k=1` question (`1800`) to vector-only, so the margin is directional rather than statistically proven.

**5. Why do we overlap chunks by `200` characters (`1000/200`) and split on boundaries?**
If a question's answer starts near the end of one chunk and finishes at the start of the next, a non-overlapping cut splits the evidence in two. Repeating 200 characters (aligned to a word boundary) preserves continuity across chunk edges. Searching backwards via `find_split_point()` for `\n\n`, `\n`, `. `, `? `, `! `, or `' '` prevents cutting sentences or function names in half.

**6. How does BM25 survive an app restart if it lives in memory?**
ChromaDB persists every chunk's `id`, text, embedding, and metadata (`filename`, `page`) on disk inside `data/chroma_db/`. When Streamlit or Python restarts, `_bm25_index` starts as `None`. On the very first `bm25_search()` or `hybrid_search()`, `build_bm25_index()` fetches all documents back from Chroma via `collection.get(...)` and rebuilds `BM25Okapi` automatically—zero re-uploading or re-embedding needed.

**7. Why does `tokenize()` use `re.findall(r"[a-z0-9_]+", text.lower())` instead of `.split()`?**
Plain `.split()` leaves punctuation attached to code identifiers—for example, `"flush_wal_to_disk()"` stays one token with `()`, so searching `"flush_wal_to_disk"` returns zero BM25 matches. The regex `[a-z0-9_]+` strips parentheses, backticks, and periods while preserving underscores `_`, keeping snake_case functions and error codes like `err_quorum_lost_503` as intact single tokens.

**8. How does `has_identifier_match()` avoid false matches on numbers like `"5"`?**
`has_identifier_match()` inspects each lowercased token from `tokenize(query)` and keeps it **only if** it contains an underscore (`_`) **or** contains both at least one letter and at least one digit (such as `v3` or `err_quorum_lost_503`). Pure numeric tokens like `"5"` or `"2026"` are ignored, so `"how do I configure Kafka partitions with 5 brokers?"` returns `False` even though `"5"` appears in the manual.

**9. Why does `rewrite_query()` skip the LLM when `history` is empty, and how does `app.py` pass history?**
Single-turn questions already contain their full topic, so calling Gemini to rewrite them would waste ~0.5–1.5 seconds of latency and API quota. In `app.py`, `handle_chat_turn()` snapshots `prior_history` from `st.session_state["messages"]` *before* appending the new question, so Turn 1 sends `history=[]` (no rewrite call) while Turn 2+ sends prior turns so pronouns like *"it"* resolve to `PF-E1042`.

**10. Why did we avoid `st.error(...) if cond else st.markdown(...)` in `app.py`?**
In Python, `a if cond else b` used as a standalone line is an expression statement (`ast.IfExp`). Streamlit's "magic" feature automatically renders the return value of any bare expression statement—and since `st.error()` and `st.markdown()` return `DeltaGenerator` objects, Streamlit printed the `DeltaGenerator` class docstring under every answer. Using a normal `if / else` block makes each call a direct statement and stops magic from rendering it.
