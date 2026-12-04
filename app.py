"""
Streamlit UI for Hybrid GraphRAG.

Run:
    streamlit run app.py
"""

import logging
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings
from src.pipeline import Pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =========================================================
# Page config
# =========================================================
st.set_page_config(
    page_title="Hybrid GraphRAG",
    page_icon="🧠",
    layout="wide",
)


# =========================================================
# Cached pipeline — loaded once per session
# =========================================================
@st.cache_resource(show_spinner="Loading indexes and models...")
def load_pipeline(use_graph: bool, use_reranker: bool):
    p = Pipeline(
        use_graph=use_graph,
        use_reranker=use_reranker,
        max_graph_nodes=None,          # graph assumed prebuilt
    )
    p.setup(rebuild=False)             # loads or builds if missing
    return p


# =========================================================
# Sidebar
# =========================================================
with st.sidebar:
    st.title("⚙️ Settings")

    use_graph    = st.toggle("Use Knowledge Graph", value=True)
    use_reranker = st.toggle("Use Reranker", value=False,
                            help="Adds latency; requires BGEReranker")
    show_sources = st.toggle("Show Sources", value=True)
    top_k        = st.slider("Top K chunks", 3, 10, 5)

    st.markdown("---")
    st.markdown(f"**LLM:** `{settings.extractor_model}`")
    st.markdown(f"**Embeddings:** `{settings.embedding_model}`")
    st.markdown(f"**Qdrant collection:** `{settings.qdrant_collection}`")

    if st.button("🔄 Clear chat"):
        st.session_state.messages = []
        st.rerun()


# =========================================================
# Main
# =========================================================
st.title("🧠 Hybrid GraphRAG")
st.caption("BM25 + Vector + Knowledge Graph + Reranker + Local LLM")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📄 Sources ({len(msg['sources'])})"):
                for i, src in enumerate(msg["sources"], 1):
                    st.markdown(
                        f"**Source {i}** | page `{src['page']}` | score `{src['score']:.3f}`"
                    )
                    st.text(src["text"])


# =========================================================
# Chat input
# =========================================================
if prompt := st.chat_input("Ask something about The 48 Laws of Power..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving + generating..."):
            try:
                pipeline = load_pipeline(use_graph, use_reranker)

                # Respect the toggle even if the cached pipeline was loaded with
                # a different use_reranker value
                pipeline.use_reranker = use_reranker
                if use_reranker:
                    pipeline._load_reranker()
                else:
                    pipeline.reranker = None

                answer, nodes = pipeline.query(prompt, top_k=top_k, return_nodes=True)

                st.markdown(answer or "_(no generator available — showing chunks only)_")

                sources = []
                if show_sources and nodes:
                    with st.expander(f"📄 Sources ({len(nodes)})"):
                        for i, n in enumerate(nodes, 1):
                            text  = n.node.get_content(metadata_mode="none")
                            page  = n.node.metadata.get("page", "?")
                            score = n.score
                            st.markdown(
                                f"**Source {i}** | page `{page}` | score `{score:.3f}`"
                            )
                            st.text(text[:500] + ("..." if len(text) > 500 else ""))
                            st.markdown("---")
                            sources.append({"page": page, "score": score, "text": text})

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer or "_(no answer generated)_",
                    "sources": sources,
                })

            except Exception as e:
                st.error(f"Error: {e}")
                logger.exception("Query failed")