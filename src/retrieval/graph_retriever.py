"""
Graph-based retriever.

Wraps your GraphRAG so it can be fused with BM25 and vector retrievers
via RRF. Exposes the same interface as BM25Indexer and VectorStore:

    search_ids(query, top_k) → [(node_id, score), ...]
    retrieve(query, top_k)   → [NodeWithScore, ...]

Because GraphRAG.retrieve() expects a list of entity names (not a free-form
query string), this class maps the query to candidate entities first by
token overlap, then delegates to GraphRAG.
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

from llama_index.core.schema import NodeWithScore

from src.config import settings
from src.graph.graph_rag import GraphRAG
from src.graph.graph_store import GraphStore

logger = logging.getLogger(__name__)


class GraphRetriever:
    def __init__(
        self,
        rag: Optional[GraphRAG] = None,
        storage_dir: Optional[str | Path] = None,
        max_hops: int = 1,
        min_entity_score: float = 1.0,
    ):
        if rag is None:
            store = GraphStore(
                storage_dir=str(storage_dir or settings.indexes_dir)
            )
            rag = store.load()
            if rag is None:
                raise FileNotFoundError(
                    f"No saved graph in {store.storage_dir}. "
                    "Run scripts/03_build_graph.py first."
                )

        self.rag = rag
        self.max_hops = max_hops
        self.min_entity_score = min_entity_score

    # ---------- query → entities ----------
    def _match_entities(self, query: str, top_k: int = 10) -> List[str]:
        """
        Turn a free-form query into a ranked list of entity names.

        Scoring:
          - +2.0 per shared token  (e.g. "enemies" ↔ "Enemies")
          - +1.0 if query token is a substring of the entity name
          - +0.5 if entity name is a substring of a query token
        """
        q_tokens = [t for t in query.lower().split() if t]
        if not q_tokens:
            return []

        q_set = set(q_tokens)
        scored: List[Tuple[str, float]] = []

        for name in self.rag.graph.nodes():
            name_lower = name.lower()
            name_tokens = set(name_lower.split())

            score = 0.0
            score += 2.0 * len(q_set & name_tokens)
            if any(tok in name_lower for tok in q_tokens):
                score += 1.0
            if any(name_lower in tok for tok in q_tokens):
                score += 0.5

            if score >= self.min_entity_score:
                scored.append((name, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        matched = [name for name, _ in scored[:top_k]]

        logger.debug(
            "Matched %d entities for %r: %s",
            len(matched), query[:50], matched,
        )
        return matched

    # ---------- search: ids only (for RRF fusion) ----------
    def search_ids(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Return (node_id, score) pairs — mirrors BM25Indexer.search_ids()
        and VectorStore.search_ids().
        """
        entities = self._match_entities(query, top_k=top_k)
        if not entities:
            return []

        results = self.rag.retrieve(
            query_entities=entities,
            top_k=top_k,
            max_hops=self.max_hops,
        )
        return [(r.node.id_, float(r.score)) for r in results]

    # ---------- search: LlamaIndex-native ----------
    def retrieve(self, query: str, top_k: int = 5) -> List[NodeWithScore]:
        """
        Return NodeWithScore objects — mirrors BM25Indexer.retrieve()
        and VectorStore.retrieve().
        """
        entities = self._match_entities(query, top_k=top_k)
        if not entities:
            logger.debug("GraphRetriever: no entity matches for %r", query)
            return []

        results = self.rag.retrieve(
            query_entities=entities,
            top_k=top_k,
            max_hops=self.max_hops,
        )
        logger.debug(
            "GraphRetriever retrieved %d nodes for %r",
            len(results), query[:50],
        )
        return results

    # ---------- stats ----------
    def get_index_size(self) -> int:
        return self.rag.graph.number_of_nodes()


# ---------- CLI test ----------
if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )

    parser = argparse.ArgumentParser(description="Graph retrieval test")
    parser.add_argument("query", type=str)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-hops", type=int, default=1,
                        help="1 = direct neighbors, 2 = 2-hop expansion")
    args = parser.parse_args()

    retriever = GraphRetriever(max_hops=args.max_hops)
    stats = retriever.rag.get_graph_stats()

    print(f"\nGraph: {stats['num_entities']} entities, "
            f"{stats['num_relationships']} relationships, "
            f"{stats['num_linked_chunks']} linked chunks")
    print(f"Query: {args.query!r}  (top_k={args.top_k}, max_hops={args.max_hops})")
    print("=" * 70)

    results = retriever.retrieve(args.query, top_k=args.top_k)
    if not results:
        print("No results.")
    else:
        for rank, r in enumerate(results, 1):
            preview = r.node.get_content(metadata_mode="none")[:150].replace("\n", " ")
            print(f"Rank {rank} | score={r.score:.3f}")
            print(f"  id_ : {r.node.id_}")
            print(f"  page: {r.node.metadata.get('page', '?')}")
            print(f"  text: {preview}...")
            print("-" * 70)