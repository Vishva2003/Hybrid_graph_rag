"""
Hybrid retriever: fuses BM25 + vector + (optional) graph via RRF.

All sources expose the same interface:
    search_ids(query, top_k) → [(node_id, score), ...]
    retrieve(query, top_k)   → [NodeWithScore, ...]

Fusion uses Reciprocal Rank Fusion:
    score(d) = Σ_sources 1 / (k + rank_source(d) + 1)

The graph retriever is optional. If it's missing or returns nothing,
fusion falls back to BM25 + vector seamlessly.
"""

import logging
from typing import List, Optional, Tuple

from llama_index.core.schema import NodeWithScore

from src.config import settings
from src.indexing.bm25_index import BM25Indexer
from src.indexing.vector_store import VectorStore

logger = logging.getLogger(__name__)


# ---------- RRF ----------
def rrf_fuse(
    ranked_lists: List[List[Tuple[str, float]]],
    k: int = 60,
) -> List[Tuple[str, float]]:
    """
    Fuse N ranked lists of (id, score) via Reciprocal Rank Fusion.

    Input scores are ignored; only rank position matters.
    Returns [(id, fused_score), ...] sorted desc.
    """
    fused: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, (nid, _) in enumerate(ranked):
            fused[nid] = fused.get(nid, 0.0) + 1.0 / (k + rank + 1)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


# ---------- retriever ----------
class HybridRetriever:
    def __init__(
        self,
        bm25: BM25Indexer,
        vector: VectorStore,
        graph=None,                       # optional GraphRetriever
        rrf_k: int = None,
        bm25_top_k: int = None,
        vector_top_k: int = None,
        graph_top_k: int = None,
    ):
        self.bm25 = bm25
        self.vector = vector
        self.graph = graph

        self.rrf_k        = rrf_k        or settings.rrf_k
        self.bm25_top_k   = bm25_top_k   or settings.bm25_top_k
        self.vector_top_k = vector_top_k or settings.vector_top_k
        self.graph_top_k  = graph_top_k  or settings.vector_top_k

        # Cache node texts so hydration works without a second lookup
        self._node_lookup = {n.id_: n for n in bm25.nodes}

        logger.info(
            "HybridRetriever ready: BM25=%d, Vector=%d, Graph=%s",
            bm25.get_index_size(),
            vector.get_index_size(),
            "on" if graph else "off",
        )

    # ---------- internals ----------
    def _hydrate(self, fused: List[Tuple[str, float]], top_k: int) -> List[NodeWithScore]:
        """Turn (node_id, fused_score) pairs into NodeWithScore objects."""
        results = []
        for nid, score in fused[:top_k]:
            node = self._node_lookup.get(nid)
            if node is None:
                # Fall back to vector store payload — the source of truth for text
                fetched = self.vector.get_node_by_id(nid) if hasattr(self.vector, "get_node_by_id") else None
                if fetched is None:
                    logger.debug("Hydration failed for %s — skipping", nid)
                    continue
                node = fetched
            results.append(NodeWithScore(node=node, score=score))
        return results

    def _collect_ranked_lists(self, query: str) -> List[List[Tuple[str, float]]]:
        ranked_lists = []

        bm25_ids = self.bm25.search_ids(query, top_k=self.bm25_top_k)
        ranked_lists.append(bm25_ids)
        logger.debug("BM25 returned %d hits", len(bm25_ids))

        vector_ids = self.vector.search_ids(query, top_k=self.vector_top_k)
        ranked_lists.append(vector_ids)
        logger.debug("Vector returned %d hits", len(vector_ids))

        if self.graph is not None:
            try:
                graph_ids = self.graph.search_ids(query, top_k=self.graph_top_k)
                if graph_ids:
                    ranked_lists.append(graph_ids)
                    logger.debug("Graph returned %d hits", len(graph_ids))
                else:
                    logger.debug("Graph returned 0 hits — skipping in fusion")
            except Exception as e:
                logger.warning("Graph retriever failed: %s — skipping", e)

        return ranked_lists

    # ---------- public API ----------
    def search_ids(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        ranked_lists = self._collect_ranked_lists(query)
        return rrf_fuse(ranked_lists, k=self.rrf_k)[:top_k]

    def retrieve(self, query: str, top_k: int = 5) -> List[NodeWithScore]:
        ranked_lists = self._collect_ranked_lists(query)
        fused = rrf_fuse(ranked_lists, k=self.rrf_k)
        results = self._hydrate(fused, top_k=top_k)
        logger.debug("Hybrid retrieved %d nodes for %r", len(results), query[:50])
        return results

    # ---------- stats ----------
    def get_index_size(self) -> dict:
        return {
            "bm25": self.bm25.get_index_size(),
            "vector": self.vector.get_index_size(),
            "graph": self.graph.get_index_size() if self.graph else 0,
        }


# ---------- factory ----------
def build_hybrid_retriever(include_graph: bool = False) -> HybridRetriever:
    """Load BM25 + vector (+ graph) from disk using settings paths."""
    from pathlib import Path

    if not settings.bm25_persist_path.exists():
        raise FileNotFoundError(
            f"BM25 index missing: {settings.bm25_persist_path}. "
            "Run python scripts/02_build_indexes.py."
        )
    bm25 = BM25Indexer.load(settings.bm25_persist_path)

    if settings.qdrant_mode == "server":
        vector = VectorStore(
            collection_name=settings.qdrant_collection,
            url=settings.qdrant_url,
        )
    else:
        if not Path(settings.qdrant_path).exists():
            raise FileNotFoundError(
                f"Qdrant path missing: {settings.qdrant_path}. "
                "Run python scripts/02_build_indexes.py."
            )
        vector = VectorStore(
            collection_name=settings.qdrant_collection,
            path=str(settings.qdrant_path),
        )

    graph = None
    if include_graph:
        from src.retrieval.graph_retriever import GraphRetriever
        graph = GraphRetriever()

    return HybridRetriever(bm25=bm25, vector=vector, graph=graph)


# ---------- CLI test ----------
if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )

    parser = argparse.ArgumentParser(description="Hybrid retrieval test")
    parser.add_argument("query", type=str)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--with-graph", action="store_true",
                        help="Include graph retriever in fusion")
    args = parser.parse_args()

    retriever = build_hybrid_retriever(include_graph=args.with_graph)
    try:
        print(
            f"\nQuery: {args.query!r}  (top_k={args.top_k}, "
            f"graph={'on' if args.with_graph else 'off'})"
        )
        print("=" * 70)

        for rank, r in enumerate(retriever.retrieve(args.query, top_k=args.top_k), 1):
            preview = r.node.get_content(metadata_mode="none")[:150].replace("\n", " ")
            print(f"Rank {rank} | score={r.score:.4f}")
            print(f"  id_ : {r.node.id_}")
            print(f"  page: {r.node.metadata.get('page', '?')}")
            print(f"  text: {preview}...")
            print("-" * 70)

            # ... all your existing print/retrieve code ...
    finally:
        retriever.vector.close()


#python -m src.retrieval.hybrid_retriever "How to use enemies?" --with-graph