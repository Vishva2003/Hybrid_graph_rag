"""
Hybrid-GraphRAG pipeline — self-healing orchestrator.

    from src.pipeline import Pipeline
    p = Pipeline()
    p.ingest()                     # builds dirs + indexes + graph as needed
    answer, nodes = p.query("How to use enemies?")

Creates directories and builds artifacts on first use. Subsequent calls
load from disk. Pass rebuild=True to force a full rebuild.
"""
import sys
import logging
import pickle
from pathlib import Path
from typing import List, Optional, Tuple

from llama_index.core.schema import NodeWithScore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings

logger = logging.getLogger(__name__)


class Pipeline:
    def __init__(
        self,
        use_reranker: bool = False,
        use_graph: bool = True,
        chunk_size: int = settings.chunk_size,
        chunk_overlap: int = settings.chunk_overlap,
        max_graph_nodes: Optional[int] = None,
    ):
        self.use_reranker = use_reranker
        self.use_graph = use_graph
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_graph_nodes = max_graph_nodes

        # Lazy-loaded components
        self.retriever = None
        self.generator = None
        self.reranker = None

        self._ensure_dirs()

    # =========================================================
    # 0. DIRECTORIES
    # =========================================================
    def _ensure_dirs(self) -> None:
        for d in (
            settings.raw_dir,
            settings.processed_dir,
            settings.indexes_dir,
            settings.evaluation_dir,
        ):
            Path(d).mkdir(parents=True, exist_ok=True)
        logger.info("Data dirs ready under %s", settings.raw_dir)

    # =========================================================
    # 1. INGEST — load or build nodes
    # =========================================================
    def ingest(self, rebuild: bool = False) -> List:
        """Load nodes_with_embeddings.pkl, or build it from data/raw/."""
        nodes_pkl = settings.processed_dir / "nodes_with_embeddings.pkl"

        if nodes_pkl.exists() and not rebuild:
            with open(nodes_pkl, "rb") as f:
                nodes = pickle.load(f)
            logger.info("Loaded %d nodes from %s", len(nodes), nodes_pkl.name)
            return nodes

        # Build from PDFs
        pdfs = sorted(settings.raw_dir.glob("*.pdf"))
        if not pdfs:
            raise FileNotFoundError(
                f"No PDFs in {settings.raw_dir}. Drop a PDF there and rerun."
            )

        from src.ingestion.loader import DocumentLoader
        from src.ingestion.chunker import Chunker
        from src.indexing.embeddings import Embedder

        loader   = DocumentLoader()
        chunker  = Chunker(self.chunk_size, self.chunk_overlap)
        embedder = Embedder(model_name=settings.embedding_model)

        all_nodes = []
        for pdf in pdfs:
            logger.info("Ingesting %s", pdf.name)
            docs = loader.load_pdf(pdf)
            nodes = chunker.chunk_documents(docs)
            nodes = embedder.embed_nodes(nodes)
            all_nodes.extend(nodes)

        with open(nodes_pkl, "wb") as f:
            pickle.dump(all_nodes, f)
        logger.info("Saved %d nodes → %s", len(all_nodes), nodes_pkl)
        return all_nodes

    # =========================================================
    # 2. BUILD INDEXES — BM25 + Qdrant
    # =========================================================
    def build_indexes(self, nodes, rebuild: bool = False) -> None:
        """Ensure BM25 + Qdrant exist. Build what's missing."""

        # --- BM25 ---
        bm25_candidates = [
            settings.bm25_persist_path,
            settings.indexes_dir / "bm25_index.pkl",
            settings.indexes_dir / "bm25.pkl",
        ]
        bm25_exists = any(p.exists() for p in bm25_candidates)
        if rebuild or not bm25_exists:
            from src.indexing.bm25_index import BM25Indexer
            logger.info("Building BM25 from %d nodes...", len(nodes))
            bm25 = BM25Indexer()
            bm25.index(nodes)
            bm25.save(settings.bm25_persist_path)
            logger.info("BM25 saved → %s", settings.bm25_persist_path)
        else:
            logger.info("BM25 index already present")

        # --- Qdrant ---
        from src.indexing.vector_store import VectorStore
        qdrant_path = Path(settings.qdrant_path)
        qdrant_path.mkdir(parents=True, exist_ok=True)

        vector = VectorStore(
            collection_name=settings.qdrant_collection,
            path=str(qdrant_path),
        )
        size = vector.get_index_size()
        if rebuild or size == 0:
            logger.info("Building Qdrant (%d points)...", len(nodes))
            vector.index(nodes)
            logger.info("Qdrant has %d points", vector.get_index_size())
        else:
            logger.info("Qdrant already has %d points", size)
        vector.close()

    # =========================================================
    # 3. BUILD GRAPH — optional
    # =========================================================
    def build_graph(self, nodes, rebuild: bool = False) -> None:
        """Ensure graph_rag.pkl exists. Build if missing (unless use_graph=False)."""
        if not self.use_graph:
            logger.info("Graph disabled (use_graph=False)")
            return

        from src.graph.graph_store import GraphStore
        store = GraphStore(storage_dir=str(settings.indexes_dir))

        if store.exists() and not rebuild:
            logger.info("Graph already present at %s", store.graph_path)
            return

        logger.info("Building graph (Ollama extraction)...")
        from src.graph.extractor import GraphExtractor
        from src.graph.graph_rag import GraphRAG

        extractor = GraphExtractor()
        extractions = extractor.extract_from_nodes(
            nodes, max_nodes=self.max_graph_nodes
        )
        rag = GraphRAG()
        rag.build_from_extractions(extractions, nodes)
        store.save(rag)
        logger.info("Graph saved → %s", store.graph_path)

    # =========================================================
    # 4. LOAD RETRIEVER
    # =========================================================
    def _load_retriever(self) -> None:
        if self.retriever is not None:
            return
        from src.retrieval.hybrid_retriever import build_hybrid_retriever
        self.retriever = build_hybrid_retriever(include_graph=self.use_graph)
        logger.info("HybridRetriever ready")

    def _load_generator(self) -> None:
        if self.generator is not None:
            return
        try:
            from src.generation.generator import Generator
            self.generator = Generator(model=settings.extractor_model)
        except Exception as e:
            logger.warning("Generator unavailable: %s", e)

    def _load_reranker(self) -> None:
        if not self.use_reranker or self.reranker is not None:
            return
        try:
            from src.retrieval.reranker import BGEReranker
            self.reranker = BGEReranker()
        except Exception as e:
            logger.warning("Reranker unavailable: %s", e)

    # =========================================================
    # 5. ONE-SHOT SETUP
    # =========================================================
    def setup(self, rebuild: bool = False) -> None:
        """Ensure dirs + all artifacts exist, then load retriever."""
        self._ensure_dirs()
        nodes = self.ingest(rebuild=rebuild)
        self.build_indexes(nodes, rebuild=rebuild)
        self.build_graph(nodes, rebuild=rebuild)
        self._load_retriever()
        self._load_generator()
        self._load_reranker()

    # =========================================================
    # 6. QUERY
    # =========================================================
    def query(
        self,
        question: str,
        top_k: int = settings.final_top_k,
        return_nodes: bool = True,
    ) -> Tuple[str, List[NodeWithScore]]:
        """Retrieve → Rerank → Generate. Returns (answer, nodes)."""
        self._load_retriever()
        self._load_generator()
        self._load_reranker()

        nodes = self.retriever.retrieve(question, top_k=max(top_k * 2, 10))

        if self.reranker is not None:
            nodes = self.reranker.rerank(question, nodes, top_k=top_k)
        else:
            nodes = nodes[:top_k]

        if self.generator is None:
            return "", nodes
        return self.generator.generate(question, nodes), nodes

    # =========================================================
    # 7. CLEANUP
    # =========================================================
    def close(self) -> None:
        if self.retriever is not None and hasattr(self.retriever, "close"):
            self.retriever.close()
        self.retriever = None


# =========================================================
# CLI test
# =========================================================
if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="Hybrid-GraphRAG pipeline")
    parser.add_argument("query", nargs="*", help="Optional question")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--with-reranker", action="store_true")
    parser.add_argument("--max-graph-nodes", type=int, default=None)
    args = parser.parse_args()

    p = Pipeline(
        use_graph=not args.no_graph,
        use_reranker=args.with_reranker,
        max_graph_nodes=args.max_graph_nodes,
    )

    try:
        p.setup(rebuild=args.rebuild)

        if args.query:
            q = " ".join(args.query)
            answer, nodes = p.query(q, top_k=5)
            print(f"\nQ: {q}\n")
            print(f"A: {answer or '(no generator)'}\n")
            for i, n in enumerate(nodes, 1):
                page = n.node.metadata.get("page", "?")
                print(f"[{i}] p{page} | score={n.score:.3f} | {n.node.text[:100]}...")
        else:
            while True:
                q = input("\nAsk (or 'exit'): ").strip()
                if q.lower() in {"exit", "quit", "q", ""}:
                    break
                answer, nodes = p.query(q, top_k=5)
                print("\n" + "-" * 60)
                print(answer or "(no generator)")
                for i, n in enumerate(nodes, 1):
                    page = n.node.metadata.get("page", "?")
                    print(f"[{i}] p{page} | score={n.score:.3f}")
    finally:
        p.close()