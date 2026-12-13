
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, cast
from itertools import islice
# Assume these imports are correct relative to your environment
from llama_index.core.schema import TextNode
from llama_index.llms.ollama import Ollama
# Assuming 'src.config' correctly handles settings
from src.config import settings
logger = logging.getLogger(__name__)


class GraphExtractor:
    """
    Batched entity/relation extractor with a persistent hash cache.
    Manages the process of extracting structured knowledge (entities and
    relationships) from TextNode chunks by utilizing Ollama for batch
    processing and a file-based cache for speed and idempotency.
    Attributes:
        model (str): The Ollama model name used for extraction.
        llm (Ollama): The initialized Ollama client instance.
        cache_path (Path): The file path where extraction cache is stored.
        use_cache (bool): Whether cache loading and saving should occur.
    """
    def __init__(
        self,
        model: str = settings.extractor_model,
        base_url: str = settings.ollama_base_url,
        temperature: float = 0.0,
        request_timeout: float = 180.0,
        batch_size: int = settings.batch_size,
        cache_path: Path = settings.cache_path,
        use_cache: bool = True,
    ):
        """
        Initializes the GraphExtractor.
        Args:
            model: The LLM model identifier.
            base_url: The base URL for the Ollama service.
            temperature: LLM temperature.
            request_timeout: Timeout for LLM calls.
            batch_size: Maximum number of chunks to process in a single API call.
            cache_path: Local path for storing the extraction cache JSON.
            use_cache: If True, attempts to load and save the cache.
        """
        self.llm = Ollama(
            model=model,
            base_url=base_url,
            temperature=temperature,
            request_timeout=request_timeout,
            # Centralizing LLM parameters improves readability
            additional_kwargs={
                "num_predict": 800,  # Batched -> more output tokens
                "num_ctx": 8192,     # More context for N chunks
            },
        )
        self.batch_size = batch_size
        self.use_cache = use_cache
        self.cache_path = Path(cache_path)
        self.cache: Dict[str, Dict[str, Any]] = {}
        # Load cache immediately upon initialization
        self._load_cache()
        # Define the system prompt as a constant, making it easier to manage
        self.system_prompt = (
            "You are an expert knowledge graph extractor. "
            "Extract important entities and relationships from the given text.\n\n"
            "Return ONLY valid JSON in this exact format:\n"
            '{\n'
            '  "entities": [\n'
            '    {"name": "Entity Name", "type": "Person|Concept|Law|Organization|Location|Other"}\n'
            "  ],\n"
            '  "relationships": [\n'
            '    {"source": "Entity A", "target": "Entity B", "relation": "short relationship description"}\n'
            "  ]\n"
            "}"
        )
    # =========================================================
    # PRIVATE METHODS (Helpers)
    # =========================================================
    def _load_cache(self) -> None:
        """Loads the extraction cache from disk if available and caching is enabled."""
        if not self.use_cache or not self.cache_path.exists():
            return
        try:
            self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            logger.info("Successfully loaded %d cached extractions.", len(self.cache))
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to decode cache JSON file at {self.cache_path}: {e}. Starting with an empty cache.")
            self.cache = {}
        except Exception as e:
            logger.warning(f"An unexpected error occurred loading cache: {e}. Starting with an empty cache.")
            self.cache = {}
    def _save_cache(self) -> None:
        """Saves the current state of the cache to disk."""
        if not self.use_cache:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(self.cache, ensure_ascii=False), encoding="utf-8"
            )
            logger.info("Cache successfully saved to %s", self.cache_path)
        except Exception as e:
            logger.error("Failed to save cache to %s: %s", self.cache_path, e)
    @staticmethod
    def _clean_json(text: str) -> str:
        """Cleans up common markdown wrapper artifacts from LLM responses."""
        text = text.strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        return text.strip()
    @staticmethod
    def _hash_text(text: str) -> str:
        """Generates a consistent MD5 hash for a given text chunk."""
        return hashlib.md5(text.encode("utf-8")).hexdigest()
    @staticmethod
    def _worth_extracting(text: str, min_chars: int = 150, min_words: int = 25) -> bool:
        """Filters out boilerplate chunks like captions or titles."""
        return len(text) >= min_chars and len(text.split()) >= min_words
    # =========================================================
    # EXTRACTION METHODS
    # =========================================================
    def extract_from_text(self, text: str) -> Dict[str, Any]:
        """
        Performs extraction for a single, isolated text chunk (fallback mode).
        """
        prompt = f"{self.system_prompt}\n\nText:\n{text}\n\nReturn only the JSON:"
        try:
            response = self.llm.complete(prompt)
            # Use json.loads directly on the cleaned text
            return json.loads(self._clean_json(response.text))
        except Exception as e:
            logger.error("Single extraction failed for chunk. Error: %s", e)
            return {"entities": [], "relationships": []}
    def extract_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """
        Sends N chunks to the LLM in a single API call for parallel extraction.
        Returns a list of dictionaries, matching the input order.
        """
        # Format the input texts with explicit chunk numbering
        numbered_content = "\n\n".join(
            f"[CHUNK {i+1}]\n{t}" for i, t in enumerate(texts)
        )
        prompt = (
            f"{self.system_prompt}\n\n"
            "Extract entities/relations from EACH chunk below. "
            "Return a single JSON object containing a list of results, "
            "where each result object corresponds to the chunk number.\n"
            'Example structure: {"results": [{"chunk": 1, "entities": [...]}, {"chunk": 2, "entities": [...]}]}\n\n'
            f"{numbered_content}\n\nReturn only the JSON object that matches the example structure:"
        )
        try:
            response = self.llm.complete(prompt)
            data = json.loads(self._clean_json(response.text))
            results: List[Dict[str, Any]] = [{"entities": [], "relationships": []} for _ in texts]
            # Process the list of results returned by the LLM
            for r in data.get("results", []):
                try:
                    idx = int(r.get("chunk", 0)) - 1
                    if 0 <= idx < len(texts):
                        results[idx] = {
                            "entities": r.get("entities", []),
                            "relationships": r.get("relationships", []),
                        }
                except (ValueError, TypeError):
                    logger.warning(f"Skipping malformed result entry: {r}")
                    continue
            return results
        except Exception as e:
            logger.error("Batch extraction failed (chunks: %d). Falling back to single-chunk processing. Error: %s",
                        len(texts), e)
            # Fallback: Process each chunk individually if batching fails
            return [self.extract_from_text(t) for t in texts]
    def extract_from_nodes(
        self,
        nodes: List[TextNode],
        max_nodes: Optional[int] = None,
        batch_size: Optional[int] = None,
        save_every: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Main entry point. Executes batched extraction, handles caching, and aggregates results.
        Args:
            nodes: List of LlamaIndex TextNodes to process.
            max_nodes: Optional limit on the number of nodes to process.
            batch_size: Optional custom batch size (overrides self.batch_size).
            save_every: How often (in batches) to save the cache to disk.
        Returns:
            A list of dictionaries, one for each input node, containing the
            extracted entities, relationships, and original metadata.
        """
        if max_nodes:
            nodes_to_process = nodes[:max_nodes]
        else:
            nodes_to_process = nodes
        bs = batch_size if batch_size is not None else self.batch_size
        # --- 1. Filter Nodes and Separate Cached vs. New ---
        nodes_to_process: List[TextNode] = []
        cached_results: Dict[str, Dict[str, Any]] = {}
        for node in nodes_to_process:
            text = node.get_content(metadata_mode="none")
            if not self._worth_extracting(text):
                # Cache skipped nodes immediately
                cached_results[node.id_] = {"entities": [], "relationships": []}
                continue
            key = self._hash_text(text)
            if self.use_cache and key in self.cache:
                # Use cached result
                cached_results[node.id_] = self.cache[key]
            else:
                # Node needs processing
                nodes_to_process.append(node)
        logger.info(
            "Node Summary: Total=%d | Cached/Skipped=%d | To Extract=%d | Batch Size=%d",
            len(nodes), len(cached_results), len(nodes_to_process), bs,
        )
        # --- 2. Process Uncached Nodes in Batches ---
        new_results: Dict[str, Dict[str, Any]] = {}
        # Optimized chunking using itertools.islice
        for b_idx, batch in enumerate(
            chunk_list(nodes_to_process, bs)
        ):
            batch_texts = [n.get_content(metadata_mode="none") for n in batch]
            logger.info(
                "Processing Batch %d/%d (Nodes %d to %d)",
                b_idx + 1,
                (len(nodes_to_process) + bs - 1) // bs,
                b_idx * bs,
                min((b_idx + 1) * bs, len(nodes_to_process))
            )
            batch_results = self.extract_batch(batch_texts)
            logger.info("✅ Batch %d completed successfully. Processed %d chunks.", b_idx + 1, len(batch))
            # Update new_results and cache with the batch output
            for i, node in enumerate(batch):
                node_result = batch_results[i]
                new_results[node.id_] = node_result
                # Update the cache with the successful result
                key = self._hash_text(node.get_content(metadata_mode="none"))
                self.cache[key] = node_result
            # Periodic cache save
            if (b_idx + 1) % save_every == 0:
                self._save_cache()
        # --- 3. Finalization ---
        # Final save of any remaining data
        self._save_cache()
        # --- 4. Assemble Output ---
        all_results = {**cached_results, **new_results}
        output: List[Dict[str, Any]] = []
        for node in nodes_to_process:
            # Retrieve the final result, prioritizing the calculated result
            entry = all_results.get(node.id_, {"entities": [], "relationships": []})
            output.append({
                "node_id": node.id_,
                "entities": entry.get("entities", []),
                "relationships": entry.get("relationships", []),
                "metadata": node.metadata,
            })
        # Summary metrics
        total_ents = sum(len(r["entities"]) for r in output)
        total_rels = sum(len(r["relationships"]) for r in output)
        logger.info(
            "Extraction complete: %d nodes processed → %d entities, %d relationships extracted.",
            len(output), total_ents, total_rels,
        )
        return output
# =========================================================
# UTILITY FUNCTIONS (for clean code, move outside the class)
# =========================================================
def chunk_list(source_list: list, chunk_size: int) -> iter:
    """
    A generator function that yields successive chunks of a list.
    Used to simplify the loop logic in extract_from_nodes.
    """
    for i in range(0, len(source_list), chunk_size):
        yield source_list[i:i + chunk_size]