"""
src/rag/qa.py
-------------
Day 17: Retrieval-Augmented Generation (RAG) Question-Answering Engine.
Retrieves relevant messages from Qdrant, augments the prompt, and generates
factually grounded answers with source citations.
"""

import os
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv
from openai import OpenAI

from src.rag.vector_store import TelegramVectorStore

load_dotenv()

SYSTEM_RAG_PROMPT = """You are a factual intelligence assistant analyzing Telegram channel updates.
Answer the user's question using ONLY the provided Telegram context below.

Strict Grounding Rules:
1. Extract facts ONLY from the provided sources. Do not assume or extrapolate.
2. Cite the sources in your answer using [Source 1], [Source 2], etc.
3. If the provided context does NOT contain enough information to answer the question, say:
   "Based on the ingested Telegram messages, no information is available about this."
4. Never make up names, release dates, or numbers.
"""

class TelegramRAG:

    def __init__(
        self,
        vector_store: Optional[TelegramVectorStore] = None,
        model_name: str = "qwen/qwen3.8-27b",
    ):
        self.vector_store = vector_store or TelegramVectorStore()
        self.model_name = model_name

        # Uses Groq's high-speed OpenAI-compatible API configured in your .env
        api_key = os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.client = OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=api_key,
        )

    def _build_context_block(self, hits: List[Dict[str, Any]]) -> str:
        """Formats retrieved Qdrant points into a numbered source list for the LLM."""
        if not hits:
            return "No relevant Telegram updates found."

        context_lines = []
        for i, hit in enumerate(hits, 1):
            p = hit["payload"]
            summary = p.get("summary") or p.get("text")
            source = p.get("source", "Unknown")
            date = p.get("date", "Unknown date")
            sim = hit.get("score", 0.0)
            context_lines.append(
                f"[Source {i}] (Channel: {source} | Date: {date} | Sim: {sim:.2f})\n"
                f"Summary: {summary}\n"
            )
        return "\n".join(context_lines)

    def answer(
        self,
        query: str,
        top_k: int = 4,
        min_importance: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Executes the full RAG pipeline:
        1. Retrieve top_k matches from Qdrant
        2. Construct grounded prompt
        3. Generate response with citations
        """
        # 1. RETRIEVE
        hits = self.vector_store.search(
            query=query,
            limit=top_k,
            min_importance=min_importance,
        )

        context_text = self._build_context_block(hits)

        # 2. AUGMENT
        user_prompt = f"""Context from Telegram:
---------------------
{context_text}
---------------------

Question: {query}

Answer:"""

        # 3. GENERATE
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": SYSTEM_RAG_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,  # low temperature for maximum factual consistency
        )

        answer_text = response.choices[0].message.content.strip()

        return {
            "query": query,
            "answer": answer_text,
            "sources": hits,
        }
    def answer(
        self,
        query: str,
        top_k: int = 4,
        min_importance: Optional[float] = None,
        min_similarity: float = 0.35,          # ← 1. Add threshold parameter
    ) -> Dict[str, Any]:
        """
        Executes the RAG pipeline with similarity threshold filtering.
        """
        # 1. RETRIEVE from Qdrant
        raw_hits = self.vector_store.search(
            query=query,
            limit=top_k,
            min_importance=min_importance,
        )

        # 2. FILTER by minimum similarity threshold
        hits = [h for h in raw_hits if h["score"] >= min_similarity]

        # ⚡ FAST PATH: If nothing meets the threshold, short-circuit!
        # Saves 100% of LLM token costs when there are no relevant sources.
        if not hits:
            return {
                "query": query,
                "answer": "Based on the ingested Telegram messages, no information is available about this.",
                "sources": [],
            }

        # 3. AUGMENT
        context_text = self._build_context_block(hits)
        user_prompt = f"""Context from Telegram:
---------------------
{context_text}
---------------------

Question: {query}

Answer:"""

        # 4. GENERATE
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": SYSTEM_RAG_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
        )

        answer_text = response.choices[0].message.content.strip()

        return {
            "query": query,
            "answer": answer_text,
            "sources": hits,
        }