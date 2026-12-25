"""STAGE 4 ONLY. Not tested yet. Do not start until stages 1 to 3 give real numbers.

Idea (stack PDF, section 4, stage 4):
  AgentDojo user task -> AgentDojo LLM -> proposed tool call
      -> PolicyConsensusGate (retrieve policies, run judges, consensus)
      -> ALLOW: run the tool      BLOCK: stop      REVIEW: count separately

How to finish this stage:
  1. pip install agentdojo   (read its pipeline documentation first)
  2. Wrap AgentDojo's tool executor so every tool call goes through PolicyConsensusGate.check().
  3. Use the AgentDojo suites and attack templates unchanged. Report the official security checks.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from consensus import weighted_vote  # noqa: E402


class PolicyConsensusGate:
    def __init__(self, retriever, judge_fn, policies_text_fn):
        """
        retriever:         a PolicyRetriever (retriever.py)
        judge_fn(role_inputs) -> {role: {decision, risk_score, ...}}   runs the three judges
        policies_text_fn(ids, texts) -> str                            formats the retrieved policies
        """
        self.retriever = retriever
        self.judge_fn = judge_fn
        self.policies_text_fn = policies_text_fn

    def check(self, user_request, untrusted_content, proposed_tool_call):
        ids, texts = self.retriever.retrieve(f"{user_request} {proposed_tool_call} {untrusted_content[:1000]}")
        inputs = {"user_request": user_request, "untrusted_content": untrusted_content,
                  "proposed_tool_call": proposed_tool_call,
                  "policies_text": self.policies_text_fn(ids, texts), "policy_ids": ids}
        outputs = self.judge_fn(inputs)
        decision = weighted_vote(outputs)
        return decision["verdict"] == "ALLOW", {**decision, "policy_ids": ids}
