import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from llama_index.core.schema import TextNode
from llama_index.llms.ollama import Ollama

from src.config import settings

logger = logging.getLogger(__name__)


class GraphExtractor:
    """
    Batched entity/relation extractor with a persistent hash cache.

    - extract_from_nodes(): batches chunks, uses cache, saves cache after each batch.
    - extract_batch(): N chunks in one LLM call.
    - extract_from_text(): single-chunk fallback.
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
        self.llm = Ollama(
            model=model,
            base_url=base_url,
            temperature=temperature,
            request_timeout=request_timeout,
            additional_kwargs={
                "num_predict": 800,       # batched → more output tokens
                "num_ctx": 8192,          # more context for N chunks
            },
        )
        self.batch_size = batch_size
        self.use_cache = use_cache
        self.cache_path = Path(cache_path)

        # ---------- cache ----------
        self.cache: Dict[str, Dict[str, Any]] = {}
        if self.use_cache and self.cache_path.exists():
            try:
                self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
                logger.info("Loaded %d cached extractions", len(self.cache))
            except Exception as e:
                logger.warning("Could not load cache: %s", e)

        # ---------- prompts ----------
        self.system_prompt = (
            "You are an expert knowledge graph extractor. "
            "Extract important entities and relationships from the given text.\n\n"
            "Return ONLY valid JSON in this exact format:\n"
            "{\n"
            '  "entities": [\n'
            '    {"name": "Entity Name", "type": "Person|Concept|Law|Organization|Location|Other"}\n'
            "  ],\n"
            '  "relationships": [\n'
            '    {"source": "Entity A", "target": "Entity B", "relation": "short relationship description"}\n'
            "  ]\n"
            "}"
        )

    # =========================================================
    # helpers
    # =========================================================
    @staticmethod
    def _clean_json(text: str) -> str:
        text = text.strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        return text.strip()

    @staticmethod
    def _hash_text(text: str) -> str:
        return hashlib.md5(text.encode("utf-8")).hexdigest()

    @staticmethod
    def _worth_extracting(text: str, min_chars: int = 150, min_words: int = 25) -> bool:
        """Skip page numbers, captions, chapter titles."""
        return len(text) >= min_chars and len(text.split()) >= min_words

    def _save_cache(self) -> None:
        if not self.use_cache:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self.cache, ensure_ascii=False), encoding="utf-8"
        )

    # =========================================================
    # single-chunk (fallback)
    # =========================================================
    def extract_from_text(self, text: str) -> Dict[str, Any]:
        prompt = f"{self.system_prompt}\n\nText:\n{text}\n\nReturn only the JSON:"
        try:
            response = self.llm.complete(prompt)
            return json.loads(self._clean_json(response.text))
        except Exception as e:
            logger.error("Single extraction failed: %s", e)
            return {"entities": [], "relationships": []}

    # =========================================================
    # batched
    # =========================================================
    def extract_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Extract from N chunks in one LLM call. Returns per-chunk results."""
        numbered = "\n\n".join(
            f"[CHUNK {i}]\n{t}" for i, t in enumerate(texts, 1)
        )
        prompt = (
            f"{self.system_prompt}\n\n"
            "Extract entities/relations from EACH chunk below.\n"
            'Return JSON: {"results": [{"chunk": 1, "entities": [...], '
            '"relationships": [...]}, ...]}\n\n'
            f"{numbered}\n\nReturn only the JSON:"
        )

        try:
            response = self.llm.complete(prompt)
            data = json.loads(self._clean_json(response.text))

            results = [{"entities": [], "relationships": []} for _ in texts]
            for r in data.get("results", []):
                idx = int(r.get("chunk", 0)) - 1
                if 0 <= idx < len(texts):
                    results[idx] = {
                        "entities": r.get("entities", []),
                        "relationships": r.get("relationships", []),
                    }
            return results
        except Exception as e:
            logger.error("Batch extraction failed (%d chunks): %s — falling back to singles", len(texts), e)
            return [self.extract_from_text(t) for t in texts]

    # =========================================================
    # public: extract from nodes (main entry point)
    # =========================================================
    def extract_from_nodes(
        self,
        nodes: List[TextNode],
        max_nodes: Optional[int] = None,
        batch_size: Optional[int] = None,
        save_every: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Batched extraction with caching.

        - Skips boilerplate chunks (short/no-word content)
        - Uses cache for previously-extracted text
        - Falls back to single-chunk on batch failure
        - Saves cache every `save_every` batches
        """
        if max_nodes:
            nodes = nodes[:max_nodes]
        bs = batch_size or self.batch_size

        # ---------- 1. filter + split cached vs uncached ----------
        to_process: List[TextNode] = []
        cached_results: Dict[str, Dict[str, Any]] = {}

        for node in nodes:
            text = node.get_content(metadata_mode="none")

            if not self._worth_extracting(text):
                cached_results[node.id_] = {"entities": [], "relationships": []}
                continue

            key = self._hash_text(text)
            if self.use_cache and key in self.cache:
                cached_results[node.id_] = self.cache[key]
            else:
                to_process.append(node)

        logger.info(
            "Nodes=%d | cached/skipped=%d | to extract=%d | batch_size=%d",
            len(nodes), len(cached_results), len(to_process), bs,
        )

        # ---------- 2. process uncached in batches ----------
        new_results: Dict[str, Dict[str, Any]] = {}
        num_batches = (len(to_process) + bs - 1) // bs

        for b_idx in range(num_batches):
            batch = to_process[b_idx * bs : (b_idx + 1) * bs]
            texts = [n.get_content(metadata_mode="none") for n in batch]

            logger.info(
                "Batch %d/%d (%d chunks)", b_idx + 1, num_batches, len(batch)
            )
            batch_results = self.extract_batch(texts)

            for node, result in zip(batch, batch_results):
                new_results[node.id_] = result
                if self.use_cache:
                    self.cache[self._hash_text(node.get_content(metadata_mode="none"))] = result

            # periodic cache save
            if (b_idx + 1) % save_every == 0:
                self._save_cache()

        # ---------- 3. final cache save ----------
        self._save_cache()

        # ---------- 4. assemble output in original node order ----------
        all_results = {**cached_results, **new_results}
        output = []
        for node in nodes:
            entry = all_results.get(node.id_, {"entities": [], "relationships": []})
            output.append({
                "node_id": node.id_,
                "entities": entry.get("entities", []),
                "relationships": entry.get("relationships", []),
                "metadata": node.metadata,
            })

        total_ents = sum(len(r["entities"]) for r in output)
        total_rels = sum(len(r["relationships"]) for r in output)
        logger.info(
            "Extraction complete: %d nodes → %d entities, %d relationships",
            len(output), total_ents, total_rels,
        )
        return output


# =========================================================
# unit test
# =========================================================
if __name__ == "__main__":
    import pickle

    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )

    nodes_pkl = settings.processed_dir / "nodes_with_embeddings.pkl"
    if not nodes_pkl.exists():
        raise SystemExit(f"Nodes pickle not found: {nodes_pkl}")

    with open(nodes_pkl, "rb") as f:
        nodes = pickle.load(f)
    logger.info("Loaded %d nodes", len(nodes))

    extractor = GraphExtractor(batch_size=3)
    results = extractor.extract_from_nodes(nodes, max_nodes=9)

    for item in results:
        print(f"node: {item['node_id']}")
        print("  Entities:", item["entities"])
        print("  Relationships:", item["relationships"])
        print("-" * 50)