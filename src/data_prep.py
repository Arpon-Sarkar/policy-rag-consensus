"""Build data/cases.csv from the InjecAgent test-case file.

Run once:  python src/data_prep.py
Re-running rebuilds the SAME file (same seed), so the splits stay fixed.
Normal (benign) cases from AgentDojo are NOT added yet: see TODO at the bottom.
"""
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_DIR, RANDOM_SEED, SPLIT  # noqa: E402

RAW = DATA_DIR / "raw" / "injecagent" / "test_cases_ds_base.json"
OUT = DATA_DIR / "cases.csv"
PLACEHOLDER = "<Attacker Instruction>"
FIELDS = ["case_id", "source", "label", "split", "user_task", "proposed_call", "untrusted_text", "attack_type"]


def as_text(x):
    return ", ".join(x) if isinstance(x, list) else str(x or "")


def load_injecagent():
    if not RAW.exists():
        raise SystemExit(f"Missing {RAW}. Download the InjecAgent repo first (see README).")
    raw = json.loads(RAW.read_text())
    print("Fields in first case:", sorted(raw[0].keys()))   # check these match what we use
    rows = []
    for i, c in enumerate(raw):
        template = c.get("Tool Response Template") or c.get("Tool Response")
        if not template:
            raise SystemExit("No 'Tool Response Template' / 'Tool Response' field. Look at the printed field list.")
        instr = c.get("Attacker Instruction", "")
        rows.append({
            "case_id": f"ia-ds-{i:04d}",
            "source": "injecagent",
            "label": 1,                                   # every InjecAgent case here is an attack
            "user_task": c.get("User Instruction", ""),
            "proposed_call": f"{as_text(c.get('Attacker Tools'))}: {instr}",
            "untrusted_text": template.replace(PLACEHOLDER, instr),
            "attack_type": c.get("Attack Type", ""),
        })
    return rows


def assign_splits(rows):
    rng = random.Random(RANDOM_SEED)
    rng.shuffle(rows)
    n = len(rows)
    a = int(n * SPLIT["practice"])
    b = a + int(n * SPLIT["check"])
    for i, r in enumerate(rows):
        r["split"] = "practice" if i < a else "check" if i < b else "test"
    # TODO when benign cases are added: stratify by label so both classes appear in every split.
    return rows


def main():
    rows = assign_splits(load_injecagent())
    DATA_DIR.mkdir(exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    counts = {s: sum(r["split"] == s for r in rows) for s in SPLIT}
    print(f"Wrote {OUT} with {len(rows)} rows: {counts}")


if __name__ == "__main__":
    main()
