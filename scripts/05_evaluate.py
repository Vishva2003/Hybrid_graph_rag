import sys
from pathlib import Path
import logging

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.ragas_eval import RAGASEvaluator
from src.config import settings

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


if __name__ == "__main__":
    # Sample test set (replace with your own)
    questions = [
        "What is Law 1 of Power?",
        "How should one deal with enemies according to the book?",
        "What does it mean to conceal your intentions?",
        "Why should you never outshine the master?",
        "What is the advice about trusting friends?",
    ]

    # Optional: add ground truth answers for better metrics
    ground_truths = [
        "Never outshine the master. Always make those above you feel superior.",
        "Never put too much trust in friends; learn how to use enemies.",
        "Conceal your intentions so that others cannot anticipate your moves.",
        "Making those above you feel superior prevents them from feeling threatened.",
        "Friends can betray you more easily; enemies can be more useful when handled correctly.",
    ]

    evaluator = RAGASEvaluator(
        top_k=5,
        use_reranker=True,
    )

    results = evaluator.evaluate_and_save(
        questions=questions,
        ground_truths=ground_truths,
        output_path=settings.ragas_output_dir
    )