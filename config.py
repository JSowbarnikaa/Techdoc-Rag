"""
WHAT:
    Central configuration file for the TechDoc RAG application. It stores all
    file paths, chunking parameters, retrieval settings, and environment-based
    LLM credentials in one place.

WHY:
    Keeping every tunable parameter in a single file prevents magic numbers
    from being scattered across modules and makes experiments (such as changing
    chunk size or similarity threshold) easy and safe to reproduce.

HOW:
    Imported by ingest.py, retriever.py, generator.py, eval.py, and app.py.
    Supports the full pipeline across Week 4 (embeddings), Week 5 (RAG),
    Week 6 (chatbot memory), and Week 7 (evaluation).
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Step 1: Resolve the project root folder and load variables from .env (if present).
# Path(__file__).resolve().parent finds the folder where config.py lives, so
# relative paths work no matter where the user runs Python from.
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env")

# Step 2: Define folder and file paths used for documents, vector storage, and evaluation.
DATA_DIR = BASE_DIR / "data"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
CHROMA_DB_DIR = DATA_DIR / "chroma_db"
EVAL_DIR = BASE_DIR / "eval"
EVAL_QUESTIONS_PATH = EVAL_DIR / "questions.json"
EVAL_RESULTS_PATH = EVAL_DIR / "results.md"

# Step 3: Define document ingestion and chunking settings.
# CHUNK_SIZE is the target character length per chunk; CHUNK_OVERLAP repeats
# characters between adjacent chunks so sentences split at a boundary are not lost.
ALLOWED_EXTENSIONS = (".pdf", ".md", ".txt")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Step 4: Define embedding, vector database, and retrieval settings.
# all-MiniLM-L6-v2 is a small, fast local SentenceTransformer model that turns
# text into 384-dimensional vectors without needing an external API call.
# SIMILARITY_THRESHOLD is the minimum cosine similarity (0 to 1) required before
# we trust retrieved chunks enough to ask the LLM to answer (unless an exact
# identifier match rescues a short technical query). Set to 0.25 because cosine
# similarity on short queries cannot separate valid natural questions (0.26-0.49)
# from adjacent-domain distractors (0.31-0.43), so this guard only blocks clearly
# unrelated queries and the prompt's "answer only from context" rule is the
# second line of defence.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHROMA_COLLECTION_NAME = "techdoc_chunks"
TOP_K = 4
SIMILARITY_THRESHOLD = 0.25

# Step 5: Read LLM credentials and model name from the .env file.
# Never hardcode the API key or model name in source code; GEMINI_MODEL is
# configured in .env (for example, gemini-3.5-flash-lite as shown in .env.example).
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "").strip()
