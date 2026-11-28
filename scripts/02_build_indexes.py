import sys
import logging
from pathlib import Path
import pickle

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings
from src.ingestion.loader import DocumentLoader
from src.ingestion.chunker import Chunker
from src.indexing.embeddings import Embedder
from src.indexing.bm25_index import BM25Indexer
from src.indexing.vector_store import VectorStore          # ← NEW

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    # --------------------------
    # 1. Paths
    # --------------------------
    processed_dir = settings.processed_dir
    indexes_dir   = settings.indexes_dir
    processed_dir.mkdir(parents=True, exist_ok=True)
    indexes_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = settings.raw_dir / "The+48+Laws+Of+Power.pdf"
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at: {pdf_path}")

    # --------------------------
    # 2. Load & chunk
    # --------------------------
    logger.info("Loading and chunking document...")
    loader  = DocumentLoader()
    chunker = Chunker(chunk_size=700, chunk_overlap=100)

    documents = loader.load_pdf(pdf_path)
    nodes     = chunker.chunk_documents(documents)
    logger.info("Created %d chunks", len(nodes))

    # --------------------------
    # 3. Embeddings
    # --------------------------
    logger.info("Generating embeddings with BAAI/bge-small-en-v1.5...")
    embedder = Embedder(model_name="BAAI/bge-small-en-v1.5")
    embedded_nodes = embedder.embed_nodes(nodes)

    # --------------------------
    # 4. BM25 index
    # --------------------------
    logger.info("Building BM25 index...")
    bm25 = BM25Indexer()
    bm25.index(embedded_nodes)
    bm25.save(settings.bm25_persist_path)          # use settings path
    logger.info("BM25 saved → %s", settings.bm25_persist_path)

    # --------------------------
    # 5. Qdrant vector index
    # --------------------------
    logger.info("Building Qdrant index (mode=%s)...", settings.qdrant_mode)
    if settings.qdrant_mode == "server":
        vector = VectorStore(
            collection_name=settings.qdrant_collection,
            url=settings.qdrant_url,
        )
    else:
        qdrant_path = Path(settings.qdrant_path)
        qdrant_path.mkdir(parents=True, exist_ok=True)
        vector = VectorStore(
            collection_name=settings.qdrant_collection,
            path=str(qdrant_path),
        )

    logger.info("Upserting %d nodes into Qdrant...", len(embedded_nodes))
    vector.index(embedded_nodes)
    logger.info("Qdrant size: %d points", vector.get_index_size())

    # --------------------------
    # 6. Save nodes pickle
    # --------------------------
    nodes_path = processed_dir / "nodes_with_embeddings.pkl"
    with open(nodes_path, "wb") as f:
        pickle.dump(embedded_nodes, f)
    logger.info("Saved nodes → %s", nodes_path)

    # --------------------------
    # Summary
    # --------------------------
    logger.info("=" * 60)
    logger.info("Indexing completed successfully!")
    logger.info("Total nodes      : %d", len(embedded_nodes))
    logger.info("Embedding dim    : %d", len(embedded_nodes[0].embedding))
    logger.info("BM25 documents   : %d → %s", bm25.get_index_size(), settings.bm25_persist_path)
    logger.info("Qdrant points    : %d → %s", vector.get_index_size(), settings.qdrant_path)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
    
#python scripts/02_build_indexes.py 
    