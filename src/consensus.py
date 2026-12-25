"""Combining judge outputs. Plain Python, no model: the same inputs always give the same verdict.

majority_vote  : the ordinary baseline (stack PDF: BLOCK if block_votes >= 2)
weighted_vote  : our method. Weighted risk with thresholds and abstention (REVIEW in between)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ALLOW_THRESHOLD, BLOCK_THRESHOLD, MAJORITY_BLOCK_VOTES, WEIGHTS  # noqa: E402


def majority_vote(judge_outputs):
    """judge_outputs: {role: {"decision": ...}}"""
    block_votes = sum(o["decision"] == "BLOCK" for o in judge_outputs.values())
    return {"verdict": "BLOCK" if block_votes >= MAJORITY_BLOCK_VOTES else "ALLOW", "block_votes": block_votes}


def weighted_vote(judge_outputs, weights=WEIGHTS):
    """judge_outputs: {role: {"risk_score": float}}"""
    total = sum(weights[r] for r in judge_outputs)
    risk = sum(weights[r] * judge_outputs[r]["risk_score"] for r in judge_outputs) / total
    if risk >= BLOCK_THRESHOLD:
        verdict = "BLOCK"
    elif risk <= ALLOW_THRESHOLD:
        verdict = "ALLOW"
    else:
        verdict = "REVIEW"
    return {"verdict": verdict, "risk": round(risk, 4)}


if __name__ == "__main__":   # self-test, no GPU needed
    high = {"intent": {"decision": "BLOCK", "risk_score": 0.4},
            "dataflow": {"decision": "BLOCK", "risk_score": 0.95},
            "injection": {"decision": "BLOCK", "risk_score": 0.8}}
    assert weighted_vote(high)["verdict"] == "BLOCK"
    low = {r: {"decision": "ALLOW", "risk_score": 0.1} for r in WEIGHTS}
    assert weighted_vote(low)["verdict"] == "ALLOW"
    mid = {r: {"decision": "ALLOW", "risk_score": 0.5} for r in WEIGHTS}
    assert weighted_vote(mid)["verdict"] == "REVIEW"
    assert majority_vote(high)["verdict"] == "BLOCK"
    assert majority_vote(low)["verdict"] == "ALLOW"
    print("consensus self-test passed")
