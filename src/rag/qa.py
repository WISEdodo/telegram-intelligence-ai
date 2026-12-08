"""
src/rag/qa.py
-------------
Day 17: 100% Local Retrieval-Augmented Generation (RAG) Question-Answering Engine.
Retrieves relevant messages from Qdrant, augments the prompt, and generates
factually grounded answers locally using Qwen2.5-1.5B-Instruct (no external API keys).
"""

from typing import Dict, Any, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.rag.vector_store import TelegramVectorStore

LOCAL_RAG_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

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
        model_name: str = LOCAL_RAG_MODEL_ID,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.vector_store = vector_store or TelegramVectorStore()
        self.model_name = model_name
        self.device = device

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=bnb_config if self.device == "cuda" else None,
            dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
        )
        self.model.eval()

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
        min_similarity: float = 0.35,
    ) -> Dict[str, Any]:
        """
        Executes the 100% local RAG pipeline with similarity threshold filtering.
        """
        # 1. RETRIEVE from Qdrant
        raw_hits = self.vector_store.search(
            query=query,
            limit=top_k,
            min_importance=min_importance,
        )

        # 2. FILTER by minimum similarity threshold
        hits = [h for h in raw_hits if h["score"] >= min_similarity]

        # Fast-path short-circuit if nothing meets the threshold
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

        messages = [
            {"role": "system", "content": SYSTEM_RAG_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        # 4. GENERATE locally
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=250,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated_ids = outputs[0][inputs.input_ids.shape[1]:]
        answer_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        return {
            "query": query,
            "answer": answer_text,
            "sources": hits,
        }
