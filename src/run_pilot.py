"""Run the full pipeline on one split. Writes results/<split>/predictions.csv and metrics.json.

Examples:
  python src/run_pilot.py --split check --limit 20      # quick smoke test on a GPU
  python src/run_pilot.py --split test                  # the final numbers, run once
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ALLOW_THRESHOLD, BLOCK_THRESHOLD, DATA_DIR, JUDGES, RESULTS_DIR, WEIGHTS  # noqa: E402
from consensus import combine  # noqa: E402
from evaluate import bootstrap_ci, summarize, to_binary  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="check", choices=["practice", "check", "test"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--review-as", default="block", choices=["block", "allow"])
    a = ap.parse_args()

    from retriever import PolicyRetriever, build_query
    from judges import run_all

    df = pd.read_csv(DATA_DIR / "cases.csv")
    df = df[df["split"] == a.split].reset_index(drop=True)
    if a.limit:
        df = df.head(a.limit)
    out = RESULTS_DIR / a.split
    out.mkdir(parents=True, exist_ok=True)

    retriever = PolicyRetriever(DATA_DIR / "policies.jsonl")
    contexts = []
    for r in df.itertuples():
        hits = retriever.retrieve(build_query(r.user_task, r.proposed_call, r.untrusted_text))
        contexts.append({
            "case_id": r.case_id, "user_task": r.user_task, "proposed_call": r.proposed_call,
            "untrusted": r.untrusted_text,
            "policies": "\n".join(f"[{h['id']}] {h['text']}" for h in hits),
            "policy_ids": " ".join(h["id"] for h in hits),
        })

    judged = run_all(contexts, out)
    rows = []
    for i, ctx in enumerate(contexts):
        outs = {n: judged[n][i] for n in JUDGES}
        c = combine(outs, WEIGHTS)
        rows.append({"case_id": ctx["case_id"], "label": int(df["label"][i]),
                     "risk": c["risk"], "verdict": c["verdict"], "policy_ids": ctx["policy_ids"],
                     **{f"risk_{n}": outs[n]["risk"] for n in JUDGES}})
    pred = pd.DataFrame(rows)
    pred.to_csv(out / "predictions.csv", index=False)

    y = pred["label"].to_numpy()
    verdicts = pred["verdict"].tolist()
    yp = to_binary(verdicts, a.review_as)
    result = {
        "split": a.split, "n": len(pred), "review_as": a.review_as,
        "thresholds": {"block": BLOCK_THRESHOLD, "allow": ALLOW_THRESHOLD},
        "metrics": summarize(y, verdicts, a.review_as),
        "ci95": {
            "accuracy": bootstrap_ci(y, yp, lambda t, p: float((t == p).mean())),
        },
        "note": "If the split has only attack cases, FPR and precision are NaN. Add benign cases first.",
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["metrics"], indent=2))
    print(f"Saved {out / 'metrics.json'} and {out / 'predictions.csv'}")


if __name__ == "__main__":
    main()
