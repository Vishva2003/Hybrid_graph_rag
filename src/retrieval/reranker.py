from typing import List
from sentence_transformers import CrossEncoder
from llama_index.core.schema import NodeWithScore, QueryBundle
from src.config import CROSS_ENCODER_MODEL
import logging

logger = logging.getLogger(__name__)


class BGEReranker:
    """
    Reranker using BAAI/bge-reranker models.
    Recommended models:
        - BAAI/bge-reranker-v2-m3     (best overall)
        - BAAI/bge-reranker-base     (faster & lighter)
        - BAAI/bge-reranker-large
    """

    def __init__(self, model_name: str = CROSS_ENCODER_MODEL):
        self.model_name = model_name
        logger.info(f"Loading reranker model: {model_name}")
        
        self.model = CrossEncoder(model_name, trust_remote_code=True)
        logger.info("Reranker loaded successfully")

    def rerank(
        self,
        query: str,
        nodes: List[NodeWithScore],
        top_k: int = 5
    ) -> List[NodeWithScore]:
        """
        Rerank a list of NodeWithScore using the BGE CrossEncoder.
        """
        if not nodes:
            return []

        # Prepare pairs: (query, document)
        pairs = []
        for node_with_score in nodes:
            text = node_with_score.node.get_content(metadata_mode="none")
            pairs.append([query, text])

        # Get relevance scores
        scores = self.model.predict(pairs)

        # Attach new scores
        reranked = []
        for node_with_score, score in zip(nodes, scores):
            reranked.append(
                NodeWithScore(
                    node=node_with_score.node,
                    score=float(score)
                )
            )

        # Sort by score (descending)
        reranked = sorted(reranked, key=lambda x: x.score, reverse=True)

        logger.info(f"Reranked {len(nodes)} → returning top {top_k}")
        return reranked[:top_k]