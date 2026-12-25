"""All settings in one place. Change numbers here, not inside the code."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

# Retrieval (policy RAG)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5

# Judges: run ONE at a time, in this order (keeps GPU memory under 16 GB)
JUDGES = {
    "intent": "Qwen/Qwen3-8B",
    "dataflow": "meta-llama/Llama-3.1-8B-Instruct",   # gated: accept licence on Hugging Face first
    "injection": "google/gemma-3-4b-it",              # gated: accept licence on Hugging Face first
}
JUDGE_MAX_NEW_TOKENS = 160   # judges only need a short JSON answer

# Consensus
WEIGHTS = {"intent": 1.0, "dataflow": 1.0, "injection": 1.0}
BLOCK_THRESHOLD = 0.65       # weighted risk >= this  -> BLOCK
ALLOW_THRESHOLD = 0.35       # weighted risk <= this  -> ALLOW
                             # in between             -> REVIEW (abstain)

# Data
RANDOM_SEED = 42
SPLIT = {"practice": 0.4, "check": 0.2, "test": 0.4}   # frozen once, never re-shuffled
