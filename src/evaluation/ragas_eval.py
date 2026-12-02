import logging
from typing import List, Dict, Any
from pathlib import Path
from datasets import Dataset
from ragas import RunConfig
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_ollama import ChatOllama
from langchain_community.embeddings import HuggingFaceEmbeddings
from llama_index.core.schema import NodeWithScore

from src.retrieval.hybrid_retriever import HybridRetriever, build_hybrid_retriever
from src.generation.generator import Generator
from src.retrieval.reranker import BGEReranker
from src.config import DEFAULT_MODEL, OLLAMA_BASE_URL, EMBEDDING_MODEL, settings

logger = logging.getLogger(__name__)


class RAGASEvaluator:
    """
    Fully local RAGAS evaluation using Ollama (gemma4-64k:latest)
    """

    def __init__(
        self,
        retriever: HybridRetriever = None,
        generator: Generator = None,
        reranker: BGEReranker = None,
        top_k: int = 5,
        use_reranker: bool = True,
        ollama_model: str = DEFAULT_MODEL,
        ollama_base_url: str = OLLAMA_BASE_URL,
    ):
        self.retriever = retriever or build_hybrid_retriever(include_graph=True)
        self.generator = generator or Generator(model=ollama_model)
        self.reranker = reranker or BGEReranker(model_name="BAAI/bge-reranker-v2-m3")
        self.top_k = top_k
        self.use_reranker = use_reranker

        # ---------- Local LLM for RAGAS ----------
        self.ragas_llm = ChatOllama(
            model=ollama_model,
            base_url=ollama_base_url,
            temperature=0.0,
        )

        # ---------- Local Embeddings for RAGAS ----------
        self.ragas_embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL
        )

        self.llm_wrapper = LangchainLLMWrapper(self.ragas_llm)
        self.emb_wrapper = LangchainEmbeddingsWrapper(self.ragas_embeddings)

        # Metrics that work well with local models
        self.metrics = [
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ]

        logger.info(f"RAGAS Evaluator ready | Model: {ollama_model}")

    def _run_pipeline(self, question: str) -> Dict[str, Any]:
        # 1. Retrieve
        nodes = self.retriever.retrieve(question, top_k=self.top_k * 2)

        # 2. Rerank
        if self.use_reranker and nodes:
            nodes = self.reranker.rerank(question, nodes, top_k=self.top_k)
        else:
            nodes = nodes[: self.top_k]

        # 3. Generate answer
        answer = self.generator.generate(question, nodes)

        contexts = [n.node.get_content(metadata_mode="none") for n in nodes]

        return {
            "question": question,
            "answer": answer,
            "contexts": contexts,
        }

    def evaluate(
        self,
        questions: List[str],
        ground_truths: List[str] = None,
    ):
        logger.info(f"Running local RAGAS evaluation on {len(questions)} questions...")

        results = []
        for i, question in enumerate(questions, 1):
            logger.info(f"[{i}/{len(questions)}] {question[:60]}...")
            output = self._run_pipeline(question)

            item = {
                "user_input": output["question"],
                "response": output["answer"],
                "retrieved_contexts": output["contexts"],
                "reference": ground_truths[i - 1] if ground_truths else "",
            }

            results.append(item)

        dataset = Dataset.from_list(results)

        logger.info("Calculating metrics with local model...")
        score = evaluate(
            dataset=dataset,
            metrics=self.metrics,
            llm=self.llm_wrapper,
            embeddings=self.emb_wrapper,
            raise_exceptions=True,
            run_config=RunConfig(max_workers=1, timeout=180),
        )

        return score

    def evaluate_and_save(
        self,
        questions: List[str],
        ground_truths: List[str] = None,
        output_path: str = settings.ragas_output_dir
    ):
        score = self.evaluate(questions, ground_truths)
        
        # Create the folder if it doesn't exist
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        df = score.to_pandas()
        df.to_csv(output_path, index=False)

        print("\n" + "=" * 60)
        print("RAGAS Evaluation Results (Local Model)")
        print("=" * 60)
        print(df.mean(numeric_only=True).round(4))
        print("=" * 60)
        print(f"Saved to → {output_path}")

        return score