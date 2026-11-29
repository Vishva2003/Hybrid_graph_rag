from llama_index.core.prompts import PromptTemplate


# ==============================
# Final Answer Generation Prompt
# ==============================

QA_PROMPT_TEMPLATE = """
You are a helpful and precise AI assistant.
Answer the user's question using ONLY the provided context.
If the context does not contain enough information, say "I don't have enough information to answer that based on the provided documents."

Be clear, structured, and concise.

Context:
{context}

Question: {question}

Answer:
"""

qa_prompt = PromptTemplate(QA_PROMPT_TEMPLATE)


# ==============================
# GraphRAG-Aware Prompt (Better)
# ==============================

GRAPH_QA_PROMPT_TEMPLATE = """
You are an intelligent assistant specialized in answering questions using both retrieved documents and knowledge graph information.

Use the following context to answer the question.
Prefer information that is supported by multiple sources or connected through relationships.

Context from documents:
{context}

Question: {question}

Instructions:
- Answer only based on the given context.
- If the answer is not present in the context, clearly say so.
- Be precise and well-structured.

Answer:
"""

graph_qa_prompt = PromptTemplate(GRAPH_QA_PROMPT_TEMPLATE)


# ==============================
# Simple System Prompt (for chat style)
# ==============================

SYSTEM_PROMPT = """
You are a helpful AI assistant built on a Hybrid GraphRAG system.
You answer questions based on the retrieved context from documents and knowledge graph.
Always be truthful and say when you don't know.
"""


# ==============================
# Query Rewriting Prompt (Optional)
# ==============================

QUERY_REWRITE_PROMPT = """
Rewrite the following user question to make it clearer and better for retrieval.
Keep the original meaning. Return only the rewritten question.

Original Question: {question}

Rewritten Question:
"""

query_rewrite_prompt = PromptTemplate(QUERY_REWRITE_PROMPT)