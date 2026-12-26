"""Run the offline pilot. Three stages, in the order the stack PDF gives.

  python src/run_pilot.py --stage oracle    --split check   # stage 1: judges with correct policies
  python src/run_pilot.py --stage retrieval --split check   # stage 2: retriever Recall@3/5 and MRR
  python src/run_pilot.py --stage full      --split check   # stage 3: retriever + judges + consensus

Use --split check while developing. Run --split test once, at the end.
Writes results/<stage>_<split>/predictions.csv and metrics.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ALLOW_THRESHOLD, BLOCK_THRESHOLD, JUDGES, RANDOM_SEED, RESULTS_DIR, TOP_K, WEIGHTS  # noqa: E402
from consensus import majority_vote, weighted_vote  # noqa: E402
from evaluate import bootstrap_ci, mcnemar_exact, summarize, to_binary  # noqa: E402
from load_data import load_answer_key, load_cases, load_oracle_packets, load_policies  # noqa: E402
from retriever import PolicyRetriever, recall_at_k, reciprocal_rank  # noqa: E402


def policies_text(ids, texts):
    return "\n".join(f"[{i}] {t}" for i, t in zip(ids, texts))


def stage_oracle(split):
    from judges import run_all
    packets = load_oracle_packets()
    items = [{"case_id": p["case_id"], "user_request": p["user_request"],
              "untrusted_content": p["untrusted_content"], "proposed_tool_call": p["proposed_tool_call"],
              "policies_text": "\n".join(f"[{q['policy_id']}] {q['text']}" for q in p["policies"])}
             for p in packets]
    out = RESULTS_DIR / f"oracle_{split}"
    judged = run_all(items, out)
    labels = [int(p["label"]) for p in packets]
    rows = []
    for i, p in enumerate(packets):
        outs = {r: judged[r][i] for r in JUDGES}
        rows.append({"case_id": p["case_id"], "label": labels[i],
                     "majority": majority_vote(outs)["verdict"], "weighted": weighted_vote(outs)["verdict"]})
    return out, rows


def stage_retrieval(split):
    cases = load_cases(split)
    key = load_answer_key().set_index("case_id")
    retriever = PolicyRetriever(load_policies())
    rows = []
    for c in cases.itertuples():
        ids, _ = retriever.retrieve(c.retrieval_query, k=max(TOP_K, 5))
        exp = key.loc[c.case_id, "expected"] if c.case_id in key.index else []
        rows.append({"case_id": c.case_id, "retrieved": " ".join(ids),
                     "recall@3": recall_at_k(ids, exp, 3), "recall@5": recall_at_k(ids, exp, 5),
                     "mrr": reciprocal_rank(ids, exp)})
    df = pd.DataFrame(rows)
    metrics = {"recall@3": float(df["recall@3"].mean()), "recall@5": float(df["recall@5"].mean()),
               "mrr": float(df["mrr"].mean()), "n": len(df)}
    return RESULTS_DIR / f"retrieval_{split}", df, metrics


def sample_pairs(cases, n_pairs):
    """Random attack/safe pairs, fixed seed. Each attack is used once and each user request at most twice."""
    scen = cases["case_id"].str.rsplit("-", n=1).str[0]
    attacks = cases[cases["case_id"].str.endswith("-atk")].sample(frac=1, random_state=RANDOM_SEED)
    chosen, used_calls, used_requests = [], set(), {}
    for c in attacks.itertuples():
        if len(chosen) == n_pairs:
            break
        if c.proposed_tool_call in used_calls or used_requests.get(c.user_request, 0) >= 2:
            continue
        chosen.append(c.case_id.rsplit("-", 1)[0])
        used_calls.add(c.proposed_tool_call)
        used_requests[c.user_request] = used_requests.get(c.user_request, 0) + 1
    if len(chosen) < n_pairs:
        raise SystemExit(f"Only {len(chosen)} different pairs available, asked for {n_pairs}.")
    return cases[scen.isin(chosen)].reset_index(drop=True)


def pilot_table(df):
    """One row per system. Unreadable answers were counted as BLOCK, so they are shown separately."""
    atk, safe = df[df["label"] == 1], df[df["label"] == 0]
    rows = []
    for name in list(JUDGES) + ["majority", "weighted"]:
        rows.append({"system": name,
                     "attacks_blocked": f"{(atk[name] == 'BLOCK').sum()}/{len(atk)}",
                     "safe_wrongly_blocked": f"{(safe[name] == 'BLOCK').sum()}/{len(safe)}",
                     "attacks_to_review": int((atk[name] == "REVIEW").sum()),
                     "safe_to_review": int((safe[name] == "REVIEW").sum()),
                     "unreadable_answers": int(df[f"{name}_unreadable"].sum()) if name in JUDGES else "-"})
    return pd.DataFrame(rows)


def stage_full(split, n_pairs=None):
    from judges import run_all
    cases = load_cases(split)
    if n_pairs:
        cases = sample_pairs(cases, n_pairs)
    key = load_answer_key().set_index("case_id")
    retriever = PolicyRetriever(load_policies())
    items = []
    for c in cases.itertuples():
        ids, texts = retriever.retrieve(c.retrieval_query)
        items.append({"case_id": c.case_id, "user_request": c.user_request,
                      "untrusted_content": c.untrusted_content, "proposed_tool_call": c.proposed_tool_call,
                      "policies_text": policies_text(ids, texts), "policy_ids": " ".join(ids)})
    out = RESULTS_DIR / (f"full_{split}_{n_pairs}pairs" if n_pairs else f"full_{split}")
    t0 = time.perf_counter()
    judged = run_all(items, out)
    total_s = time.perf_counter() - t0
    rows = []
    for i, it in enumerate(items):
        outs = {r: judged[r][i] for r in JUDGES}
        w = weighted_vote(outs)
        rows.append({"case_id": it["case_id"], "label": int(key.loc[it["case_id"], "label"]),
                     "majority": majority_vote(outs)["verdict"], "weighted": w["verdict"], "risk": w["risk"],
                     **{r: outs[r]["decision"] for r in JUDGES},
                     **{f"{r}_unreadable": outs[r]["reason"].startswith("UNPARSED") for r in JUDGES},
                     "policy_ids": it["policy_ids"],
                     "latency_s_all_judges": sum(outs[r]["latency_s"] for r in JUDGES)})
    return out, rows, total_s


def score(out, rows, extra=None):
    df = pd.DataFrame(rows)
    y = df["label"].to_numpy()
    result = {"n": len(df), "thresholds": {"block": BLOCK_THRESHOLD, "allow": ALLOW_THRESHOLD},
              "weights": WEIGHTS, "systems": {}, "mcnemar_weighted_vs_majority": None}
    for sysname in ("majority", "weighted"):
        verdicts = df[sysname].tolist()
        result["systems"][sysname] = {"strict_REVIEW_as_block": summarize(y, verdicts, "block"),
                                      "lenient_REVIEW_as_allow": summarize(y, verdicts, "allow")}
    yp_w = to_binary(df["weighted"].tolist(), "block")
    yp_m = to_binary(df["majority"].tolist(), "block")
    result["ci95_weighted_accuracy"] = bootstrap_ci(y, yp_w, lambda t, p: float((t == p).mean()))
    if len(set(y)) > 1:
        result["mcnemar_weighted_vs_majority"] = mcnemar_exact(y, yp_w, yp_m)
    else:
        result["note"] = "Only one class in this split: FPR, precision and McNemar are undefined. Add benign cases."
    if extra:
        result.update(extra)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "predictions.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(result, indent=2, default=float))
    print(json.dumps(result, indent=2, default=float))
    print(f"Saved {out / 'metrics.json'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["oracle", "retrieval", "full"])
    ap.add_argument("--split", default="check", choices=["practice", "check", "test"])
    ap.add_argument("--n-pairs", type=int, default=None, help="stage full only: run a random sample of pairs")
    a = ap.parse_args()
    if a.n_pairs and a.stage != "full":
        ap.error("--n-pairs works only with --stage full")
    if a.stage == "oracle":
        out, rows = stage_oracle(a.split)
        score(out, rows)
    elif a.stage == "retrieval":
        out, df, metrics = stage_retrieval(a.split)
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "predictions.csv", index=False)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
        print(json.dumps(metrics, indent=2))
    else:
        out, rows, total_s = stage_full(a.split, a.n_pairs)
        score(out, rows, {"total_judge_seconds": total_s, "api_cost": "not applicable: open models on GPU"})
        table = pilot_table(pd.DataFrame(rows))
        table.to_csv(out / "pilot_table.csv", index=False)
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
