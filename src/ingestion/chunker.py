import logging
import re
from typing import Any, Dict, List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from llama_index.core.schema import Document, TextNode

from src.config import settings

logger = logging.getLogger(__name__)

# 48 Laws of Power structural markers
LAW_PATTERN = re.compile(
    r"LAW\s+(\d{1,2})\s*\n+\s*([A-Z][A-Z\s,'\-]{5,80})",
    re.MULTILINE,
)
SECTION_PATTERN = re.compile(
    r"^\s*(JUDGMENT|TRANSGRESSION OF THE LAW|OBSERVANCE OF THE LAW|KEYS TO POWER|REVERSALS)\s*$",
    re.MULTILINE,
)


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


class Chunker:
    """
    Structure-aware chunker.

    For 48 Laws of Power: detects Law/section boundaries and emits one
    chunk per (law, section). For any other document: falls back to
    RecursiveCharacterTextSplitter.
    """

    def __init__(
        self,
        chunk_size: int = settings.chunk_size,
        chunk_overlap: int = settings.chunk_overlap,
        min_chunk_len: int = 30,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_len = min_chunk_len

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
            is_separator_regex=False,
        )

    # ---------- public API ----------
    def chunk_documents(self, documents: List[Document]) -> List[TextNode]:
        # Concatenate all pages into one stream, tracking page offsets
        stream: List[str] = []
        page_offsets: List[tuple] = []
        cursor = 0
        for doc in documents:
            text = doc.text
            page = doc.metadata.get("page")
            stream.append(text)
            page_offsets.append((cursor, cursor + len(text), page))
            cursor += len(text) + 2
            stream.append("\n\n")
        full_text = "".join(stream)
        logger.info("Concatenated %d pages into %d chars", len(documents), len(full_text))

        # Try structured path
        nodes = self._chunk_structured(full_text, page_offsets, documents)
        if nodes:
            logger.info("Created %d structured chunks", len(nodes))
            return nodes

        # Fallback: plain recursive chunking
        logger.info("No structural markers found — using plain chunking")
        nodes = self._chunk_plain(documents)
        logger.info("Created %d plain chunks", len(nodes))
        return nodes

    # ---------- structured path ----------
    def _chunk_structured(
        self, full_text: str, page_offsets: List[tuple], documents: List[Document]
    ) -> List[TextNode]:
        law_spans: List[Dict[str, Any]] = []
        for m in LAW_PATTERN.finditer(full_text):
            law_spans.append({
                "law_number": int(m.group(1)),
                "law_title": m.group(2).strip(),
                "start": m.start(),
            })

        if not law_spans:
            return []

        # dedupe TOC duplicates — keep last occurrence per law number
        seen: Dict[int, Dict[str, Any]] = {}
        for span in law_spans:
            seen[span["law_number"]] = span
        law_spans = sorted(seen.values(), key=lambda s: s["start"])

        for i, span in enumerate(law_spans):
            span["end"] = (
                law_spans[i + 1]["start"] if i + 1 < len(law_spans) else len(full_text)
            )

        file_name = documents[0].metadata.get("file_name", "doc") if documents else "doc"
        nodes: List[TextNode] = []

        for law in law_spans:
            law_text = full_text[law["start"]:law["end"]].strip()
            if len(law_text) < self.min_chunk_len:
                continue

            # Level 1 — full law
            page = self._page_for(law["start"], page_offsets)
            nodes.append(TextNode(
                id_=f"{file_name}::law{law['law_number']:02d}",
                text=law_text,
                metadata={
                    "file_name": file_name,
                    "law_number": law["law_number"],
                    "law_title": law["law_title"],
                    "section": "full_law",
                    "hierarchy": f"Law {law['law_number']}",
                    "page": page,
                    "level": 1,
                },
            ))

            # Level 2/3 — sections within law
            for section in self._split_sections(law_text):
                section_text = section["text"].strip()
                if len(section_text) < self.min_chunk_len:
                    continue

                base_id = f"{file_name}::law{law['law_number']:02d}::{section['slug']}"
                page = self._page_for(law["start"] + section["offset"], page_offsets)

                if len(section_text) <= self.chunk_size:
                    nodes.append(TextNode(
                        id_=base_id,
                        text=section_text,
                        metadata={
                            "file_name": file_name,
                            "law_number": law["law_number"],
                            "law_title": law["law_title"],
                            "section": section["slug"],
                            "hierarchy": f"Law {law['law_number']} > {section['name']}",
                            "page": page,
                            "level": 2,
                            "parent_law_id": f"{file_name}::law{law['law_number']:02d}",
                        },
                    ))
                else:
                    for idx, sub in enumerate(self.text_splitter.split_text(section_text)):
                        if len(sub) < self.min_chunk_len:
                            continue
                        nodes.append(TextNode(
                            id_=f"{base_id}::c{idx}",
                            text=sub,
                            metadata={
                                "file_name": file_name,
                                "law_number": law["law_number"],
                                "law_title": law["law_title"],
                                "section": section["slug"],
                                "hierarchy": f"Law {law['law_number']} > {section['name']} > part {idx + 1}",
                                "page": page,
                                "level": 3,
                                "parent_law_id": f"{file_name}::law{law['law_number']:02d}",
                                "parent_section_id": base_id,
                            },
                        ))

        return nodes

    # ---------- plain fallback ----------
    def _chunk_plain(self, documents: List[Document]) -> List[TextNode]:
        nodes: List[TextNode] = []
        global_idx = 0

        for doc in documents:
            chunks = self.text_splitter.split_text(doc.text)
            page = doc.metadata.get("page")

            for local_idx, chunk in enumerate(chunks):
                if len(chunk) < self.min_chunk_len:
                    continue
                node_id = (
                    f"{doc.metadata.get('file_name', 'doc')}::p{page}::c{local_idx}"
                )
                nodes.append(TextNode(
                    id_=node_id,
                    text=chunk,
                    metadata={
                        **doc.metadata,
                        "chunk_id": local_idx,
                        "global_chunk_id": global_idx,
                        "char_length": len(chunk),
                        "level": 3,
                    },
                    ref_doc_id=doc.doc_id,
                ))
                global_idx += 1

        return nodes

    # ---------- helpers ----------
    def _split_sections(self, law_text: str) -> List[Dict[str, Any]]:
        matches = list(SECTION_PATTERN.finditer(law_text))
        if not matches:
            return [{"slug": "body", "name": "Body", "text": law_text, "offset": 0}]

        sections: List[Dict[str, Any]] = []
        for i, m in enumerate(matches):
            start = m.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(law_text)
            name = m.group(1).strip()
            sections.append({
                "slug": _slugify(name),
                "name": name,
                "text": law_text[start:end],
                "offset": start,
            })
        return sections

    @staticmethod
    def _page_for(char_offset: int, page_offsets: List[tuple]) -> int:
        for start, end, page in page_offsets:
            if start <= char_offset < end:
                return page
        return page_offsets[-1][2] if page_offsets else 0