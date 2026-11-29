from typing import List, Optional
from llama_index.core.schema import NodeWithScore
from llama_index.llms.ollama import Ollama
from src.generation.prompts import graph_qa_prompt, qa_prompt
from src.config import DEFAULT_MODEL
import logging

logger = logging.getLogger(__name__)


class Generator:
    """
    Generates final answers using a local Ollama model (Gemma).
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,          # Change if needed (e.g. gemma2:2b or gemma2:9b)
        temperature: float = 0.2,
        request_timeout: float = 120.0
    ):
        self.model_name = model

        self.llm = Ollama(
            model=model,
            temperature=temperature,
            request_timeout=request_timeout,
            # base_url="http://localhost:11434"  # default
        )

        logger.info(f"Generator initialized with Ollama model: {model}")

    def _format_context(self, nodes: List[NodeWithScore]) -> str:
        """Combine retrieved nodes into a single context string"""
        context_parts = []
        for i, node_with_score in enumerate(nodes, 1):
            text = node_with_score.node.get_content(metadata_mode="none")
            score = node_with_score.score
            context_parts.append(f"[Document {i} | Score: {score:.3f}]\n{text}")
        
        return "\n\n".join(context_parts)

    def generate(
        self,
        query: str,
        nodes: List[NodeWithScore],
        use_graph_prompt: bool = True
    ) -> str:
        """
        Generate final answer from query + retrieved nodes.
        """
        if not nodes:
            return "I don't have enough information to answer this question."

        context = self._format_context(nodes)

        # Choose prompt
        prompt_template = graph_qa_prompt if use_graph_prompt else qa_prompt
        final_prompt = prompt_template.format(
            context=context,
            question=query
        )

        logger.info(f"Generating answer with {self.model_name}...")

        try:
            response = self.llm.complete(final_prompt)
            return response.text.strip()
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            return f"Error while generating answer: {str(e)}"