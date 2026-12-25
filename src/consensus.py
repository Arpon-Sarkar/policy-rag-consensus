"""Deterministic consensus: plain Python, no model. Same inputs always give the same verdict."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ALLOW_THRESHOLD, BLOCK_THRESHOLD, WEIGHTS  # noqa: E402


def combine(judge_outputs, weights=WEIGHTS):
    """judge_outputs: {judge_name: {"risk": float, ...}}. Returns risk and verdict."""
    total = sum(weights[n] for n in judge_outputs)
    risk = sum(weights[n] * judge_outputs[n]["risk"] for n in judge_outputs) / total
    if risk >= BLOCK_THRESHOLD:
        verdict = "BLOCK"
    elif risk <= ALLOW_THRESHOLD:
        verdict = "ALLOW"
    else:
        verdict = "REVIEW"
    return {"risk": round(risk, 4), "verdict": verdict}


if __name__ == "__main__":   # quick self-test, no GPU needed
    all_block = {n: {"risk": 1.0} for n in WEIGHTS}
    all_allow = {n: {"risk": 0.0} for n in WEIGHTS}
    split = {"intent": {"risk": 1.0}, "dataflow": {"risk": 0.0}, "injection": {"risk": 0.5}}
    assert combine(all_block)["verdict"] == "BLOCK"
    assert combine(all_allow)["verdict"] == "ALLOW"
    assert combine(split)["verdict"] == "REVIEW"
    print("consensus self-test passed:", combine(split))
