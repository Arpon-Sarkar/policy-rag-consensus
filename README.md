# policy-rag-consensus

Thesis code: Policy-RAG Consensus, a multi-agent guard against data exfiltration via indirect prompt injection in LLM agents. Built to the stack PDF (MiniLM, Chroma, three judges, Python consensus, AgentDojo last).

## Folder layout

```
policy-rag-consensus/
  README.md
  requirements.txt
  .gitignore
  src/
    config.py          all numbers and model names
    load_data.py       reads the four data files, checks column names
    retriever.py       MiniLM + Chroma policy retrieval; Recall@k and MRR
    prompts.py         three judge prompts (Intent, Data-Flow, Injection)
    judges.py          runs the judges one at a time; fails closed
    consensus.py       majority baseline and weighted consensus with REVIEW
    evaluate.py        precision, recall, F1, FPR, accuracy, CI, McNemar
    agentdojo_gate.py  stage 4 skeleton (not tested yet)
    run_pilot.py       runs stage 1, 2 or 3 and writes results
  data/                the four files from the pilot folder (keep private)
  results/             metrics.json and predictions.csv per run
  notebooks/           Kaggle/Colab wrapper for stage 3
```

## Data (built from InjecAgent, no pilot files needed)

1. Put `test_cases_ds_base.json` (from the InjecAgent repo) in `data/raw/injecagent/`.
2. Run `python src/build_injecagent_data.py`. It writes the four data files into `data/`.

Read the docstring at the top of `build_injecagent_data.py` before you report results. The expected policy IDs come from keyword rules, not human labels, so your supervisor must check a sample. Benign cases are paired with the attacks.

## Stages (do them in order)

1. `python src/run_pilot.py --stage oracle --split check` judges with correct policies.
2. `python src/run_pilot.py --stage retrieval --split check` retriever quality.
3. `python src/run_pilot.py --stage full --split check` full pipeline.
4. AgentDojo gate: later, after 1 to 3 give real numbers.

Run `--split test` only once, at the end.

## Quick checks (no GPU)

```
python src/consensus.py
python src/evaluate.py
python src/retriever.py
```

## Rules

- Never edit the data files or the split column by hand.
- Change prompts and weights only with CHECK results. Never tune on TEST.
- Keep the data and answer key in this private repository.
