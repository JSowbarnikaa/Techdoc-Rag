"""
WHAT:
    Embeds document chunks locally with sentence-transformers, stores them in a
    persistent ChromaDB collection, and performs vector, BM25, and hybrid
    Reciprocal Rank Fusion (RRF) search.

WHY:
    Vector search captures meaning and synonyms, while BM25 catches exact
    technical strings such as error codes and function names. Combining both
    with RRF avoids the blind spots of either method alone.

HOW:
    Reads storage and model settings from config.py, indexes chunks created by
    ingest.py, and serves ranked results to generator.py and eval.py.
    Demonstrates Week 4 (embeddings and vector search) and Week 5 (hybrid RAG).
"""

import re

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

import config

# Module-level caches keep the embedding model, Chroma handle, and in-memory
# BM25 index warm across queries inside the same Python process.
_embedder: SentenceTransformer | None = None
_chroma_client: chromadb.PersistentClient | None = None
_collection = None
_bm25_index: BM25Okapi | None = None
_bm25_chunks: list[dict] = []


def get_embedder() -> SentenceTransformer:
    """
    Load and cache the local SentenceTransformer embedding model.

    Inputs:
        None. Uses config.EMBEDDING_MODEL_NAME.
    Outputs:
        SentenceTransformer: Loaded embedding model instance.
    Example:
        >>> model = get_embedder()  # doctest: +SKIP
    """
    global _embedder
    if _embedder is None:
        # Try loading from the local HuggingFace cache first for fast offline startup;
        # download only on the very first run when the model is not cached yet.
        try:
            _embedder = SentenceTransformer(
                config.EMBEDDING_MODEL_NAME, local_files_only=True
            )
        except Exception:
            _embedder = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
    return _embedder


def get_collection():
    """
    Open or create the persistent ChromaDB collection configured for cosine distance.

    Inputs:
        None. Uses config.CHROMA_DB_DIR and config.CHROMA_COLLECTION_NAME.
    Outputs:
        chromadb.Collection: Persistent Chroma collection handle.
    Example:
        >>> col = get_collection()  # doctest: +SKIP
    """
    global _chroma_client, _collection
    if _collection is None:
        # Step 1: Ensure the persistence folder exists and open the Chroma client.
        config.CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=str(config.CHROMA_DB_DIR))

        # Step 2: Create/open collection using cosine distance (distance = 1 - cosine_sim).
        _collection = _chroma_client.get_or_create_collection(
            name=config.CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def tokenize(text: str) -> list[str]:
    """
    Extract lowercase alphanumeric-and-underscore tokens for BM25 matching.

    Inputs:
        text (str): Input query or document chunk text.
    Outputs:
        list[str]: Lowercase identifier and word tokens without punctuation.
    Example:
        >>> tokenize("flush_wal_to_disk() forces `ERR_QUORUM_LOST_503`.")
        ['flush_wal_to_disk', 'forces', 'err_quorum_lost_503']
    """
    # Keep underscores '_' inside [a-z0-9_]+ so error codes and snake_case
    # function names stay whole tokens, while stripping punctuation like '()',
    # backticks, and periods that otherwise break exact BM25 matches.
    return re.findall(r"[a-z0-9_]+", text.lower())


def build_bm25_index() -> None:
    """
    Rebuild the in-memory BM25 index from chunks currently stored in ChromaDB.

    Inputs:
        None. Reads directly from the persistent Chroma collection on disk.
    Outputs:
        None. Populates _bm25_chunks and _bm25_index in memory.
    Example:
        >>> build_bm25_index()  # doctest: +SKIP
    """
    global _bm25_index, _bm25_chunks
    collection = get_collection()
    stored = collection.get(include=["documents", "metadatas"])

    ids = stored.get("ids") or []
    docs = stored.get("documents") or []
    metas = stored.get("metadatas") or []

    # Step 1: Handle an empty Chroma collection cleanly.
    if not ids:
        _bm25_chunks = []
        _bm25_index = None
        return

    # Step 2: Reconstruct chunk dicts and fit BM25Okapi on their lowercase tokens.
    _bm25_chunks = [
        {
            "id": cid,
            "text": doc,
            "filename": meta.get("filename", "unknown"),
            "page": int(meta.get("page", 1)),
        }
        for cid, doc, meta in zip(ids, docs, metas)
    ]
    _bm25_index = BM25Okapi([tokenize(chunk["text"]) for chunk in _bm25_chunks])


def index_chunks(chunks: list[dict]) -> int:
    """
    Embed chunks locally and upsert them into ChromaDB, then refresh BM25.

    Inputs:
        chunks (list[dict]): Chunk dicts with keys {id, text, filename, page}.
    Outputs:
        int: Number of chunks indexed.
    Example:
        >>> index_chunks([])
        0
    """
    global _bm25_index, _bm25_chunks
    if not chunks:
        return 0

    # Step 1: Turn each chunk's text into a dense embedding vector.
    texts = [chunk["text"] for chunk in chunks]
    embeddings = get_embedder().encode(texts, normalize_embeddings=True).tolist()

    # Step 2: Upsert into Chroma so re-indexing the same file updates cleanly.
    collection = get_collection()
    collection.upsert(
        ids=[chunk["id"] for chunk in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[
            {"filename": chunk["filename"], "page": int(chunk["page"])}
            for chunk in chunks
        ],
    )

    # Step 3: Reset and rebuild BM25 from Chroma so disk and memory stay in sync.
    _bm25_index = None
    _bm25_chunks = []
    build_bm25_index()
    return len(chunks)


def index_count() -> int:
    """
    Return the number of chunks currently stored in ChromaDB.

    Inputs:
        None.
    Outputs:
        int: Total indexed chunk count.
    Example:
        >>> isinstance(index_count(), int)  # doctest: +SKIP
        True
    """
    return get_collection().count()


def clear_index() -> None:
    """
    Delete all chunks from ChromaDB and clear the in-memory BM25 index.

    Inputs:
        None.
    Outputs:
        None. Leaves an empty cosine-distance collection ready for new documents.
    Example:
        >>> clear_index()  # doctest: +SKIP
    """
    global _collection, _bm25_index, _bm25_chunks
    get_collection()
    if _chroma_client is not None:
        try:
            _chroma_client.delete_collection(name=config.CHROMA_COLLECTION_NAME)
        except Exception:
            pass
    _collection = None
    _bm25_index = None
    _bm25_chunks = []
    get_collection()


def vector_search(query: str, k: int = config.TOP_K) -> list[dict]:
    """
    Search ChromaDB by cosine similarity (similarity = 1 - cosine_distance).

    Inputs:
        query (str): User search query.
        k (int): Maximum number of chunks to return.
    Outputs:
        list[dict]: Ranked chunks with 'similarity' and 'vector_similarity'.
    Example:
        >>> vector_search("leader election", k=2)  # doctest: +SKIP
    """
    total = index_count()
    if total == 0 or k <= 0 or not query.strip():
        return []

    # Step 1: Embed the query using the same model used during indexing.
    query_vec = get_embedder().encode([query], normalize_embeddings=True).tolist()

    # Step 2: Query Chroma and convert cosine distance into cosine similarity.
    res = get_collection().query(
        query_embeddings=query_vec,
        n_results=min(k, total),
        include=["documents", "metadatas", "distances"],
    )

    # Step 3: Package each hit with uniform metadata and cosine similarity (1 - distance,
    # where distance=0 means identical meaning direction).
    hits: list[dict] = []
    for cid, doc, meta, dist in zip(
        res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        sim = 1.0 - float(dist)
        hits.append({
            "id": cid, "text": doc,
            "filename": meta.get("filename", "unknown"),
            "page": int(meta.get("page", 1)),
            "similarity": sim, "vector_similarity": sim,
        })
    return hits


def bm25_search(query: str, k: int = config.TOP_K) -> list[dict]:
    """
    Search indexed chunks using BM25 exact-term scoring (regex tokenization).

    Inputs:
        query (str): User search query.
        k (int): Maximum number of matching chunks to return.
    Outputs:
        list[dict]: Ranked chunks with positive 'bm25_score'.
    Example:
        >>> bm25_search("ERR_QUORUM_LOST_503", k=2)  # doctest: +SKIP
    """
    if k <= 0 or index_count() == 0:
        return []

    # Step 1: Rebuild BM25 lazily from Chroma if this is a fresh process start.
    if _bm25_index is None:
        build_bm25_index()
    query_tokens = tokenize(query)
    if _bm25_index is None or not query_tokens:
        return []

    # Step 2: Score every chunk and keep only chunks with at least one token match.
    scores = _bm25_index.get_scores(query_tokens)
    ranked_idx = sorted(
        (i for i, score in enumerate(scores) if score > 0),
        key=lambda i: scores[i],
        reverse=True,
    )[:k]

    # Step 3: Return copies of matching chunks with their BM25 score attached.
    return [{**_bm25_chunks[i], "bm25_score": float(scores[i])} for i in ranked_idx]


def hybrid_search(query: str, k: int = config.TOP_K) -> list[dict]:
    """
    Combine vector and BM25 rankings using Reciprocal Rank Fusion (RRF).

    Inputs:
        query (str): User search query.
        k (int): Number of fused top results to return.
    Outputs:
        list[dict]: Chunks sorted by 'rrf_score', each with 'vector_similarity'.
    Example:
        >>> hybrid_search("ERR_QUORUM_LOST_503", k=4)  # doctest: +SKIP
    """
    total = index_count()
    if total == 0 or k <= 0 or not query.strip():
        return []

    # Step 1: Fetch a wider candidate pool from both retrievers so RRF can reward
    # chunks that rank well across both lists even when k is small (like k=1).
    pool_k = min(max(k * 3, 10), total)
    vec_hits = vector_search(query, pool_k)
    bm25_hits = bm25_search(query, pool_k)

    # Step 2: Accumulate RRF score = sum(1 / (60 + rank)) over both rankings.
    # The smoothing constant 60 prevents rank #1 from overpowering ranks #2-#4,
    # and chunks found only by BM25 get vector_similarity = 0.0.
    fused: dict[str, dict] = {}
    for rank, chunk in enumerate(vec_hits, start=1):
        fused[chunk["id"]] = {**chunk, "rrf_score": 1.0 / (60 + rank)}
    for rank, chunk in enumerate(bm25_hits, start=1):
        cid = chunk["id"]
        if cid not in fused:
            fused[cid] = {**chunk, "vector_similarity": 0.0, "rrf_score": 0.0}
        fused[cid]["rrf_score"] += 1.0 / (60 + rank)

    # Step 3: Sort fused candidates from highest RRF score to lowest and slice top k.
    ranked = sorted(fused.values(), key=lambda c: c["rrf_score"], reverse=True)
    return ranked[:k]
