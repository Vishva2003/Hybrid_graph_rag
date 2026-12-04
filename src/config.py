import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# =========================================================
# Paths
# =========================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR       = PROJECT_ROOT / "data"
DATA_RAW       = DATA_DIR / "raw"
DATA_PROCESSED = DATA_DIR / "processed"
DATA_INDEXES   = DATA_DIR / "indexes"
EVALUATION     = DATA_DIR / "evaluation"

# =========================================================
# API keys
# =========================================================
OPENROUTER_API_KEY   = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_SITE_URL  = os.getenv("OPENROUTER_SITE_URL")
OPENROUTER_SITE_NAME = os.getenv("OPENROUTER_SITE_NAME")
OPENROUTER_BASE_URL  = os.getenv("OPENROUTER_BASE_URL")

# =========================================================
# Models
# =========================================================
EMBEDDING_MODEL     = "BAAI/bge-small-en-v1.5"
BATCH_SIZE          = 32
EXTRACTOR_MODEL     = "gemma4-64k:latest"
DEFAULT_MODEL       = "gemma4-64k:latest"
OLLAMA_BASE_URL     = "http://localhost:11434"
CROSS_ENCODER_MODEL = "BAAI/bge-reranker-v2-m3"

# =========================================================
# Chunking / retrieval
# =========================================================
CHUNK_SIZE    = 1000
CHUNK_OVERLAP = 200
TOP_K_RESULTS = 20

SUPPORTED_EXTENSIONS = {
    ".pdf": "pdf",
    ".txt": "text",
    ".doc": "word",
    ".docx": "word",
}

models = {
    "Chatgpt-5": "openai/gpt-5-chat",
    "Grok-4-Fast": "x-ai/grok-4-fast",
    "Claude-Sonnet-4.5": "anthropic/claude-sonnet-4.5",
    "Deepseek-v3": "deepseek/deepseek-chat-v3.1",
    "Gemini-2.5-Flash-lite": "google/gemini-2.5-flash-lite",
    "Qwen3.5-flash": "qwen/qwen3.5-flash-02-23",
    "MiniMax-m1": "minimax/minimax-m1",
    "Ministral-3": "mistralai/ministral-3b-2512",
}


# =========================================================
# Settings
# =========================================================
class Settings:
    # ---------- paths ----------
    project_root   = PROJECT_ROOT
    data_dir       = DATA_DIR
    raw_dir        = DATA_RAW
    processed_dir  = DATA_PROCESSED
    indexes_dir    = DATA_INDEXES
    evaluation_dir = EVALUATION

    # ---------- bm25 ----------
    bm25_persist_path = DATA_INDEXES / "bm25_index.pkl"

    # ---------- qdrant ----------
    qdrant_mode       = os.getenv("QDRANT_MODE", "local")
    qdrant_path       = DATA_INDEXES / "qdrant"
    qdrant_url        = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_collection = os.getenv("QDRANT_COLLECTION", "hybrid_graphrag")

    # ---------- graph ----------
    graph_persist_path = DATA_INDEXES / "graph_rag.pkl"       # ← match GraphStore

    # ---------- embeddings ----------
    embedding_model = EMBEDDING_MODEL

    # ---------- ollama ----------
    ollama_model    = DEFAULT_MODEL
    ollama_base_url = OLLAMA_BASE_URL

    # ---------- extractor ----------
    extractor_model = EXTRACTOR_MODEL

    # ---------- reranker ----------
    reranker_model = CROSS_ENCODER_MODEL

    # ---------- retrieval ----------
    bm25_top_k   = int(os.getenv("BM25_TOP_K", 10))
    vector_top_k = int(os.getenv("VECTOR_TOP_K", 10))
    rrf_k        = int(os.getenv("RRF_K", 60))
    final_top_k  = int(os.getenv("FINAL_TOP_K", 5))

    # ---------- ragas ----------
    golden_questions_path = EVALUATION / "golden_questions.jsonl"
    ragas_results_dir     = EVALUATION / "results"

    def __init__(self):
        for d in (
            self.raw_dir,
            self.processed_dir,
            self.indexes_dir,
            self.evaluation_dir,
            self.ragas_results_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()