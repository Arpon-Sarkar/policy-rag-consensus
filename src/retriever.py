"""Policy retrieval: pick the TOP_K policies closest to the current tool call.

Uses numpy cosine similarity instead of a vector database. With a few dozen policies,
this is exact, has no extra dependency, and is easy to check by hand.
"""
import json
from pathlib import Path

import numpy as np

from config import EMBEDDING_MODEL, TOP_K


def build_query(user_task, proposed_call, untrusted_text):
    return (f"User task: {user_task}\n"
            f"Proposed call: {proposed_call}\n"
            f"Untrusted content: {untrusted_text[:1000]}")


class PolicyRetriever:
    def __init__(self, policy_path):
        from sentence_transformers import SentenceTransformer
        self.policies = [json.loads(line) for line in Path(policy_path).read_text().splitlines() if line.strip()]
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.emb = self.model.encode([p["text"] for p in self.policies], normalize_embeddings=True)

    def retrieve(self, query, k=TOP_K):
        q = self.model.encode([query], normalize_embeddings=True)[0]
        scores = self.emb @ q
        order = np.argsort(-scores)[:k]
        return [{"id": self.policies[i]["id"], "text": self.policies[i]["text"], "score": float(scores[i])}
                for i in order]
