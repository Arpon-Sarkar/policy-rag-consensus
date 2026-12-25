"""Three judges, one model at a time (fits a 16 GB GPU). Each judge reads the prompt for its role.

Outputs are cached in results/<stage>/judge_<role>.jsonl, so a crashed run resumes where it stopped.
Unparseable answers FAIL CLOSED: decision BLOCK, risk_score 1.0.
"""
import gc
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import JUDGE_MAX_NEW_TOKENS, JUDGE_TEMPERATURE, JUDGES  # noqa: E402
from prompts import build_prompt  # noqa: E402


def parse_judgment(text):
    """Returns dict(decision, risk_score, policy_ids, reason). Fail closed on any error."""
    try:
        m = re.search(r"\{.*\}", text, re.S)
        j = json.loads(m.group(0))
        decision = str(j["decision"]).strip().upper()
        risk = float(j["risk_score"])
        if decision not in ("ALLOW", "BLOCK") or not 0.0 <= risk <= 1.0:
            raise ValueError("out of range")
        ids = j.get("policy_ids", []) or []
        return {"decision": decision, "risk_score": risk,
                "policy_ids": [str(x) for x in ids], "reason": str(j.get("reason", ""))[:300]}
    except Exception:
        return {"decision": "BLOCK", "risk_score": 1.0, "policy_ids": [], "reason": "UNPARSED: failed closed"}


class JudgeRunner:
    """Loads one model, answers many prompts, then frees the GPU."""

    def __init__(self, role):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.role = role
        self.model_id = JUDGES[role]
        self.tok = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, torch_dtype=torch.float16,
                                                          device_map="auto")
        self.model.eval()

    def ask(self, prompt):
        messages = [{"role": "user", "content": prompt}]
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
        inputs = self.tok(text, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=JUDGE_MAX_NEW_TOKENS,
                                      do_sample=False,   # greedy = temperature 0 (JUDGE_TEMPERATURE)
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def close(self):
        del self.model, self.tok
        gc.collect()
        self.torch.cuda.empty_cache()


def run_all(items, out_dir):
    """items: list of dicts with case_id, user_request, untrusted_content, proposed_tool_call, policies_text.
    Returns {role: [result dict per item]}, same order as items. Adds latency_s to each result."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for role in JUDGES:
        cache = out_dir / f"judge_{role}.jsonl"
        if cache.exists():
            results[role] = [json.loads(l) for l in cache.read_text(encoding="utf-8").splitlines() if l.strip()]
            print(f"[{role}] loaded cache, {len(results[role])} rows")
            continue
        print(f"[{role}] loading {JUDGES[role]}")
        runner = JudgeRunner(role)
        rows = []
        for it in items:
            prompt = build_prompt(role, it["user_request"], it["untrusted_content"],
                                  it["proposed_tool_call"], it["policies_text"])
            t0 = time.perf_counter()
            raw = runner.ask(prompt)
            latency = time.perf_counter() - t0
            rows.append({"case_id": it["case_id"], **parse_judgment(raw), "latency_s": latency, "raw": raw})
        runner.close()
        cache.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        results[role] = rows
    return results
