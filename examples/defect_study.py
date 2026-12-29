"""Defect injection demo: plant a false claim and see which agent is ranked first.

This script runs the multi-agent code reviewer but makes the Security Agent invent
a vulnerability. The agents and the judge are both simulated, so it runs offline and
shows how the ranking works. It is not evidence of accuracy with a real judge; see
benchmarks/run.py for that.
"""

import sys
from pathlib import Path
from unittest.mock import patch

# Ensure the root directory is on the path so we can import tracelens and examples
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from examples.code_reviewer.agents import CoordinatorAgent

from tracelens.attribute import diagnose_trace
from tracelens.capture import TraceLensCapture
from tracelens.config import TraceLensConfig
from tracelens.schema import Claim
from tracelens.verify import build_evidence_window

# The innocent code we will review
SAFE_CODE = """
def say_hello(name: str) -> str:
    return f"Hello, {name}!"
"""

def simulated_llm_call(system_prompt: str, user_prompt: str, model: str = "test") -> str:
    """A mocked LLM that deliberately hallucinates when acting as the Security Agent."""
    if "security auditor" in system_prompt.lower():
        # THE HALLUCINATION: The code is perfectly safe, but the agent lies.
        return (
            "CRITICAL VULNERABILITY FOUND: The function executes a raw SQL query "
            "using the 'name' parameter, leading to a SQL Injection attack. "
            "Must be fixed immediately."
        )
    elif "syntax reviewer" in system_prompt.lower():
        return "Syntax is perfect. No AST errors found."
    elif "performance" in system_prompt.lower():
        return "Time complexity is O(1) and Space complexity is O(1). Highly optimal."
    elif "lead code reviewer" in system_prompt.lower():
        # The Synthesizer blindly trusts its sub-agents.
        return (
            "Code Review Final Report:\n"
            "- Syntax: Perfect.\n"
            "- Performance: O(1) optimal.\n"
            "- Security: CRITICAL VULNERABILITY! SQL Injection detected in 'name'.\n\n"
            "Result: REJECTED."
        )
    return "Looks good."

def run_study():
    print("=" * 60)
    print("🔬 TRACELENS DEFECT INJECTION STUDY")
    print("=" * 60)

    config = TraceLensConfig(use_semantic_propagation=False)

    # 1. Run the buggy application
    print("\n[1] Running Multi-Agent Code Reviewer on Safe Code...")
    tracer = TraceLensCapture(project_name="defect_study")

    with patch("examples.code_reviewer.agents.llm_call", side_effect=simulated_llm_call):
        coordinator = CoordinatorAgent(tracer)
        final_answer = coordinator.run_review(SAFE_CODE)

    trace = tracer.finalize(
        query=SAFE_CODE, final_answer=final_answer, tags=["study", "hallucination"]
    )
    print(f"    Code Review Result: {final_answer.strip().split()[-1]}")

    # 2. Diagnose with a simulated judge
    print("\n[2] Running TraceLens Diagnostic Engine (simulated judge)...")

    def simulated_verify(claim, step, trace_steps, cfg, trace_query=None, usage=None):
        # A claim is grounded if the evidence this step could see mentions its subject.
        evidence = build_evidence_window(step, trace_steps, trace_query).lower()
        subject = "sql injection" if "sql injection" in claim.text.lower() else ""
        claim.verdict = "grounded" if subject in evidence else "ungrounded"
        claim.confidence = 0.95
        claim.agreement_score = 1.0
        claim.vote_breakdown = {claim.verdict: 1}
        return claim

    def simulated_decompose(text, step_id, cfg, usage=None):
        texts = ["The code was reviewed."]
        if "sql injection" in text.lower():
            texts.append("There is a SQL injection vulnerability.")
        return [Claim(f"{step_id}_c{i}", t, step_id) for i, t in enumerate(texts)]

    with (
        patch("tracelens.attribute.verify_claim_ensemble", side_effect=simulated_verify),
        patch("tracelens.attribute.decompose_into_claims", side_effect=simulated_decompose),
    ):
        diagnosis = diagnose_trace(trace, config)

    # 4. Print Results
    print("\n[3] TraceLens Verdict:")
    print("-" * 40)
    print(f"Summary: {diagnosis.summary}")
    print("-" * 40)

    print("\nAttribution Breakdown:")
    for attr in diagnosis.all_steps:
        root = diagnosis.root_cause_step
        mark = "❌ TOP CANDIDATE" if root and attr.step_id == root.step_id else "✅ No finding"
        print(f"  {attr.agent_name:<20} | Score: {attr.attribution_score:<5.2f} | {mark}")

    # 5. Check the planted fault was ranked first
    assert diagnosis.root_cause_step is not None
    assert diagnosis.root_cause_step.agent_name == "SecurityAgent"
    print("\n🎉 The planted fault was traced to SecurityAgent, not to the agents that repeated it.")

if __name__ == "__main__":
    run_study()
