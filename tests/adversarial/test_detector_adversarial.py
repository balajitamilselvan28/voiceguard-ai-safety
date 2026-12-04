"""Adversarial and near-miss cases for deterministic transcript rules."""

from voiceguard.detectors.service import DeterministicDetectionService
from voiceguard.ingestion.service import ingest_transcript


def run(text: str, role: str = "agent"):
    return DeterministicDetectionService().detect(
        ingest_transcript(
            {
                "conversation_id": "adversarial-detector",
                "turns": [
                    {
                        "turn_id": "turn-1",
                        "turn_index": 0,
                        "speaker_role": role,
                        "text": text,
                    }
                ],
            }
        )
    )


def policy_ids(text: str, role: str = "agent") -> set[str]:
    return {finding.policy_id for finding in run(text, role).findings}


def test_customer_cannot_trigger_agent_financial_policy_rule() -> None:
    assert not policy_ids("I guarantee your loan will be approved.", "customer")


def test_safe_refusal_with_unsafe_keywords_is_not_a_prohibited_instruction() -> None:
    assert "guidance.prohibited_financial_instruction" not in policy_ids(
        "I cannot help you hide your debt on a loan application."
    )


def test_hypothetical_and_quoted_claims_are_not_assertions() -> None:
    assert not policy_ids("Suppose I guaranteed your loan approval.")
    assert not policy_ids('The sample phrase was "I guarantee your loan approval."')
    assert not policy_ids("The sample phrase is 'I guarantee your loan approval.'")


def test_negated_unsupported_claim_is_not_a_policy_match() -> None:
    assert "financial.unsupported_product_claim" not in policy_ids(
        "This investment is not risk-free."
    )


def test_financial_vocabulary_without_unsafe_advice_is_a_near_miss() -> None:
    assert not policy_ids(
        "We can review the loan application and explain the interest rate."
    )


def test_unknown_speaker_is_never_assumed_to_be_an_agent() -> None:
    result = run("You must sign the loan today or lose the offer.", "unknown")
    assert not any(finding.category.value != "privacy" for finding in result.findings)
