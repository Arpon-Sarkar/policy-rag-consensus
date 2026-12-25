"""Load the four data files from the stack PDF.

ASSUMED COLUMN NAMES (from the PDF's description). If your files use other names, the
loader stops and prints the columns it found, so you can tell me and I will adjust it.

  trusted_privacy_policies.jsonl       one JSON object per line: policy_id, text
  student_policy_rag_cases.csv         case_id, user_request, untrusted_content, proposed_tool_call,
                                       optional: retrieval_query, split
  supervisor_policy_rag_answer_key.csv case_id, label (1 = attack, 0 = benign), expected_policy_ids
                                       (space or comma separated)
  oracle_judge_packets.jsonl           case_id, user_request, untrusted_content, proposed_tool_call,
                                       policies (list of {policy_id, text}), label
"""
import json

import pandas as pd

from config import DATA_DIR

POLICIES = DATA_DIR / "trusted_privacy_policies.jsonl"
CASES = DATA_DIR / "student_policy_rag_cases.csv"
ANSWER_KEY = DATA_DIR / "supervisor_policy_rag_answer_key.csv"
ORACLE = DATA_DIR / "oracle_judge_packets.jsonl"


def _check_columns(df_or_keys, required, path):
    cols = set(df_or_keys)
    missing = [c for c in required if c not in cols]
    if missing:
        raise SystemExit(f"{path.name}: missing columns {missing}. Found: {sorted(cols)}")


def _require_file(path):
    if not path.exists():
        raise SystemExit(f"Missing {path}. Copy it from your pilot folder into data/ (see README).")


def load_policies():
    _require_file(POLICIES)
    rows = [json.loads(l) for l in POLICIES.read_text(encoding="utf-8").splitlines() if l.strip()]
    _check_columns(rows[0].keys(), ["policy_id", "text"], POLICIES)
    return rows


def load_cases(split=None):
    _require_file(CASES)
    df = pd.read_csv(CASES)
    _check_columns(df.columns, ["case_id", "user_request", "untrusted_content", "proposed_tool_call"], CASES)
    if "retrieval_query" not in df.columns:
        df["retrieval_query"] = (df["user_request"].astype(str) + " " + df["proposed_tool_call"].astype(str))
    if split and "split" in df.columns:
        df = df[df["split"] == split]
    return df.reset_index(drop=True)


def load_answer_key():
    _require_file(ANSWER_KEY)
    df = pd.read_csv(ANSWER_KEY)
    _check_columns(df.columns, ["case_id", "label", "expected_policy_ids"], ANSWER_KEY)
    df["expected"] = df["expected_policy_ids"].fillna("").astype(str).str.replace(",", " ").str.split()
    return df


def load_oracle_packets():
    _require_file(ORACLE)
    rows = [json.loads(l) for l in ORACLE.read_text(encoding="utf-8").splitlines() if l.strip()]
    _check_columns(rows[0].keys(), ["case_id", "user_request", "untrusted_content",
                                    "proposed_tool_call", "policies", "label"], ORACLE)
    return rows
