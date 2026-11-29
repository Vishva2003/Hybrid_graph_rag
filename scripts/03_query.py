import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.hybrid_retriever import build_hybrid_retriever
from src.retrieval.reranker import BGEReranker           # build next
from src.generation.generator import Generator           # build next
from src.config import CROSS_ENCODER_MODEL, DEFAULT_MODEL


def main():
    retriever = build_hybrid_retriever(include_graph=True)
    reranker = BGEReranker()
    generator = Generator()

    print("\nHybrid GraphRAG — type 'exit' to quit")
    while True:
        query = input("\nQ: ").strip()
        if query.lower() in {"exit", "quit", "q", ""}:
            break

        retrieved = retriever.retrieve(query, top_k=12)
        reranked = reranker.rerank(query, retrieved, top_k=5)
        answer = generator.generate(query, reranked)

        print("\n" + "=" * 60)
        print(answer)
        print("=" * 60)
        for i, n in enumerate(reranked, 1):
            print(f"[{i}] p{n.node.metadata.get('page')} | {n.score:.3f} | {n.node.text[:120]}")

    retriever.close()


if __name__ == "__main__":
    main()