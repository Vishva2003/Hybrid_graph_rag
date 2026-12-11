import sys
import logging
import argparse
from pathlib import Path

# Add project root to path

from src.pipeline import HybridGraphRAGPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)


def build_indexes(pdf_path: str):
    """Build all indexes from a PDF"""
    pipeline = HybridGraphRAGPipeline(
        ollama_model="gemma4-64k:latest",
        use_graph=True,
        use_reranker=True,
    )
    pipeline.build_indexes(pdf_path)
    print("\nIndexes built successfully!")


def interactive_query():
    """Simple interactive chat interface"""
    pipeline = HybridGraphRAGPipeline(
        ollama_model="gemma4-64k:latest",
        use_graph=True,
        use_reranker=True,
    )
    pipeline.load_indexes(include_graph=True)

    print("\n" + "=" * 60)
    print("Hybrid GraphRAG is ready!")
    print("Type your question (or 'exit' to quit)")
    print("=" * 60)

    while True:
        try:
            question = input("\nYou: ").strip()
            if question.lower() in {"exit", "quit", "q"}:
                print("Goodbye!")
                break
            if not question:
                continue

            print("\nThinking...")
            answer = pipeline.query(question, top_k=5)
            print(f"\nAssistant: {answer}")

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            logger.error(f"Error: {e}")
            print(f"\nError occurred: {e}")


def single_query(question: str):
    """Run a single query and print the answer"""
    pipeline = HybridGraphRAGPipeline(
        ollama_model="gemma4-64k:latest",
        use_graph=True,
        use_reranker=True,
    )
    pipeline.load_indexes(include_graph=True)

    answer = pipeline.query(question, top_k=5)
    print("\n" + "=" * 60)
    print(f"Question: {question}")
    print("=" * 60)
    print(f"\nAnswer:\n{answer}\n")


def main():
    parser = argparse.ArgumentParser(description="Hybrid GraphRAG System")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Build command
    build_parser = subparsers.add_parser("build", help="Build indexes from PDF")
    build_parser.add_argument(
        "--pdf",
        type=str,
        default="data/raw/The+48+Laws+Of+Power.pdf",
        help="Path to the PDF file"
    )

    # Query command
    query_parser = subparsers.add_parser("query", help="Ask a single question")
    query_parser.add_argument("question", type=str, help="Your question")

    # Chat command
    subparsers.add_parser("chat", help="Start interactive chat")

    args = parser.parse_args()

    if args.command == "build":
        build_indexes(args.pdf)
    elif args.command == "query":
        single_query(args.question)
    elif args.command == "chat":
        interactive_query()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()