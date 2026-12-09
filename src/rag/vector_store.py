"""
src/rag/vector_store.py
-----------------------
Day 16: Qdrant Vector Store interface for semantic search over Telegram intel.
"""

import os

from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from sentence_transformers import SentenceTransformer

COLLECTION_NAME = "telegram_messages"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
VECTOR_DIMENSION = 384


class TelegramVectorStore:

    def __init__(self, host: str = os.getenv("QDRANT_HOST", "localhost"), port: int = 6333):
        # 1. Connect to Qdrant and load the SentenceTransformer
        self.client = QdrantClient(host=host, port=port)
        self.encoder = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self._ensure_collection()

    def _ensure_collection(self):
        """Creates the collection if it does not exist."""
        collections = [c.name for c in self.client.get_collections().collections]
        if COLLECTION_NAME not in collections:
            self.client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=qmodels.VectorParams(
                    size=VECTOR_DIMENSION,
                    distance=qmodels.Distance.COSINE,
                ),
            )

    def upsert_messages(self, messages: List[Dict[str, Any]]) -> int:
        """
        Embeds messages and stores them in Qdrant with payload metadata.
        Returns the count of upserted points.
        """
        if not messages:
            return 0

        # We embed the summary (or text if summary is empty) for semantic search
        texts_to_embed = [
            m.get("summary") or m.get("text") or "" for m in messages
        ]
        embeddings = self.encoder.encode(texts_to_embed, show_progress_bar=False)

        points = []
        for i, m in enumerate(messages):
            points.append(
                qmodels.PointStruct(
                    id=m["id"],  # integer ID from messages_clean.id
                    vector=embeddings[i].tolist(),
                    payload={
                        "clean_id": m["id"],
                        "raw_id": m.get("raw_id"),
                        "source": m.get("source"),
                        "summary": m.get("summary"),
                        "text": m.get("text"),
                        "score": m.get("score"),
                        "date": str(m.get("date")),
                        "guardrail_passed": m.get("guardrail_passed", True),
                    },
                )
            )

        self.client.upsert(collection_name=COLLECTION_NAME, points=points)
        return len(points)

    def search(
        self,
        query: str,
        limit: int = 5,
        min_importance: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Semantic search for messages matching query.
        """
        query_vector = self.encoder.encode(query).tolist()

        # Optional Qdrant filter for importance score
        query_filter = None
        if min_importance is not None:
            query_filter = qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="score",
                        range=qmodels.Range(gte=min_importance),
                    )
                ]
            )

        response = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
        )

        return [
            {
                "score": hit.score,  # Cosine similarity score
                "payload": hit.payload,
            }
            for hit in response.points
        ]