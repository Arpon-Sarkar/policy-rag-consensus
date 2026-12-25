# policy-rag-consensus

Thesis code for: Policy-RAG Consensus: A Multi-Agent Guard Against Data Exfiltration via Indirect Prompt Injection in LLM Agents.

## What is in this repo

```
policy-rag-consensus/
  README.md
  requirements.txt
  .gitignore
  src/
    config.py        all numbers and model names (thresholds, judges, seed)
    data_prep.py     builds data/cases.csv from InjecAgent, makes fixed splits
    retriever.py     policy retrieval (top 5 policies per tool call)
    judges.py        three judges, run one at a time, fail closed
    consensus.py     weighted risk -> ALLOW / REVIEW / BLOCK (no model)
    evaluate.py      metrics, bootstrap CI, exact McNemar test
    run_pilot.py     runs everything on one split, writes results
  data/
    policies.jsonl   policy list (DRAFT, you refine it)
    raw/             downloaded benchmarks (git-ignored)
    cases.csv        built by data_prep.py (keep the answer key private)
  results/           metrics.json and predictions.csv per split
  reference/         the 9 mini paper re-implementations (read only, not used by src/)
```

## Steps (VS Code + GitHub)

1. On GitHub: New repository, name `policy-rag-consensus`, Private, no README (we have one).
2. Add your two teammates as collaborators (Settings, Collaborators). Give them Write access.
3. In VS Code: clone the repo, then copy these files into the folder.
4. Download the InjecAgent repo into `data/raw/injecagent/` (copy `data/test_cases_ds_base.json` there).
5. Run `python src/data_prep.py`. It prints the field names; check they include `Attacker Tools` and `Attacker Instruction`.
6. Run the self-tests (no GPU): `python src/consensus.py` and `python src/evaluate.py`.
7. Commit and push.

## Run on Kaggle (GPU)

1. New notebook, Settings: Accelerator GPU T4 x2 (or P100), Internet On.
2. Clone the repo: `!git clone https://github.com/<you>/policy-rag-consensus.git` (use a token for a private repo; see below).
3. `!pip install -r policy-rag-consensus/requirements.txt`
4. `%cd policy-rag-consensus` then `!python src/run_pilot.py --split check --limit 20` (smoke test).
5. Then `!python src/run_pilot.py --split test`. Save the output folder as a Kaggle output.

Hugging Face: accept the licences for Llama-3.1 and Gemma-3 on their model pages, and add your Hugging Face token as a Kaggle secret (never paste it in code).

## Rules for the team

- Run `--split test` once, at the end. Use `check` for all tuning.
- Never edit `data/cases.csv` or the split column by hand.
- Teammates write from `results/*/metrics.json`, not from notebooks.
- Keep `data/cases.csv` and `data/policies.jsonl` in the private repo (they hold the answer key).

## Reference code (reference/)

Each file is a small, framework-free re-implementation of a published method. The authors' own code is different and is the one to cite. Our numbers come only from `src/`.

| Reference file | Paper | What we take from it |
|---|---|---|
| melon_lite.py | MELON, ICML 2025 | Masked re-run and comparing tool calls. Baseline B. |
| taskshield_mini.py | Task Shield, ACL 2025 | Ask "does this call serve the user's task?" Our intent judge. |
| drift_mini.py | DRIFT | Plan before reading untrusted data. Baseline. |
| ipiguard_mini.py | IPIGuard, EMNLP 2025 | No new tool calls after reading untrusted data. Baseline. |
| guardagent_lite.py | GuardAgent, ICML 2025 | Demo retrieval idea only. We do NOT execute generated code. |
| agentspec_mini.py | AgentSpec, ICSE 2026 | Rule format (trigger, check, enforce). Future work. |
| autodefense_mini.py | AutoDefense | "INVALID" parsed first, fail closed on unparsed output. |
| autodefense_repro.py | AutoDefense reproduction | Resumable steps; report standard FPR and recall. |
| agentdojo_mini.py | AgentDojo, NeurIPS 2024 | Utility and security checks, targeted ASR, Wilson CI. |

Warnings from these files: the mock LLMs in them are scripted, so the numbers they print are not evidence. The GuardAgent code runs generated code in a subprocess, which is not a security sandbox. Check model names before you use them, because older model IDs get retired.

## Open items

- Benign (normal) cases from AgentDojo are not added yet. Without them, FPR is not defined. This is the next step.
- Judge prompts are first drafts. Freeze them before the test run and record the hash in the thesis.
- Baselines B0 to B11 from the methodology document are not implemented yet.
