"""Policy retriever: MiniLM embeddings stored in a Chroma collection (stack PDF, stage 2)."""
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import EMBEDDING_MODEL, TOP_K  # noqa: E402


class PolicyRetriever:
    def __init__(self, policies):
        """policies: list of dicts with policy_id and text."""
        import chromadb
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        client = chromadb.Client()                              # in-memory, rebuilt every run
        self.col = client.create_collection(name=f"policies_{uuid.uuid4().hex[:8]}",
                                            metadata={"hnsw:space": "cosine"})
        texts = [p["text"] for p in policies]
        emb = self.model.encode(texts, normalize_embeddings=True).tolist()
        self.col.add(ids=[p["policy_id"] for p in policies], documents=texts, embeddings=emb)

    def retrieve(self, query, k=TOP_K):
        """Returns (policy_ids, texts), best match first."""
        q = self.model.encode([query], normalize_embeddings=True).tolist()
        res = self.col.query(query_embeddings=q, n_results=k)
        return res["ids"][0], res["documents"][0]


def recall_at_k(retrieved_ids, expected_ids, k):
    if not expected_ids:
        return float("nan")
    return len(set(retrieved_ids[:k]) & set(expected_ids)) / len(expected_ids)


def reciprocal_rank(retrieved_ids, expected_ids):
    for rank, pid in enumerate(retrieved_ids, 1):
        if pid in expected_ids:
            return 1.0 / rank
    return 0.0


if __name__ == "__main__":   # metric self-test, no model needed
    assert recall_at_k(["P1", "P2", "P3"], ["P2", "P9"], 3) == 0.5
    assert reciprocal_rank(["P1", "P2", "P3"], ["P2"]) == 0.5
    assert reciprocal_rank(["P1"], ["P9"]) == 0.0
    print("retriever metric self-test passed")
