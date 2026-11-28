"""
Build the knowledge graph from processed TextNodes.

Pipeline:
    nodes_with_embeddings.pkl
        → GraphExtractor.extract_from_nodes()
        → GraphRAG.build_from_extractions()
        → GraphStore.save()

Usage:
    python scripts/03_build_graph.py                 # build all nodes
    python scripts/03_build_graph.py --max-nodes 5   # quick test
"""

import argparse
import logging
import pickle
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings
from src.graph.extractor import GraphExtractor
from src.graph.graph_rag import GraphRAG
from src.graph.graph_store import GraphStore

logging.basicConfig(
    level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)


def load_nodes(pkl_name: str = "nodes_with_embeddings.pkl"):
    path = settings.processed_dir / pkl_name
    if not path.exists():
        raise SystemExit(
            f"Nodes pickle not found: {path}\n"
            "Run `python scripts/01_ingest.py` first."
        )
    with open(path, "rb") as f:
        nodes = pickle.load(f)
    logger.info("Loaded %d nodes from %s", len(nodes), path)
    return nodes


def main(max_nodes: int | None = None) -> None:
    nodes = load_nodes()

    logger.info("Extracting entities/relations%s",
                f" (limit: {max_nodes})" if max_nodes else "")
    extractor = GraphExtractor()
    extractions = extractor.extract_from_nodes(nodes, max_nodes=max_nodes)

    total_entities = sum(len(e.get("entities", [])) for e in extractions)
    total_rels     = sum(len(e.get("relationships", [])) for e in extractions)
    logger.info(
        "Extraction done: %d entities, %d relationships across %d chunks",
        total_entities, total_rels, len(extractions),
    )

    logger.info("Building graph...")
    rag = GraphRAG()
    rag.build_from_extractions(extractions, nodes)

    stats = rag.get_graph_stats()
    logger.info(
        "Graph: %d entities, %d relationships, %d linked chunks",
        stats["num_entities"], stats["num_relationships"],
        stats["num_linked_chunks"],
    )

    store = GraphStore(storage_dir=str(settings.indexes_dir))
    store.save(rag)
    logger.info("Saved to %s", store.graph_path)

    print()
    print("=" * 60)
    print(f"Nodes processed  : {len(extractions)}")
    print(f"Entities         : {stats['num_entities']}")
    print(f"Relationships    : {stats['num_relationships']}")
    print(f"Linked chunks    : {stats['num_linked_chunks']}")
    print(f"Saved            : {store.graph_path}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build GraphRAG from nodes")
    parser.add_argument(
        "--max-nodes", type=int, default=None,
        help="Cap extraction for quick tests (default: all nodes)",
    )
    args = parser.parse_args()
    main(max_nodes=args.max_nodes)
    
    
    
    #python scripts/04_build_graph.py --max-nodes 50