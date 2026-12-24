"""Lambda: check one answer, asking the model only when the guardrail is unsure."""
import os

import boto3

from .judges import GuardrailJudge, JudgeError, ModelJudge


def check_answer(guardrail, model, event, low, high):
    for field in ("source", "query", "answer"):
        if not isinstance(event.get(field), str) or not event[field].strip():
            return {"error": f"'{field}' must be a non-empty string"}
    parts = event["source"], event["query"], event["answer"]
    try:
        first = guardrail.check(*parts)
        result = {"grounding_score": first.score}
        if first.score < low or first.score >= high:
            return result | {"grounded": first.score >= high, "decided_by": "guardrail"}
        second = model.check(*parts)
        return result | {
            "grounded": second.supported,
            "decided_by": "model",
            "reason": second.reason,
        }
    except JudgeError as err:
        # Unknown is not a pass. The caller decides whether to block or review.
        return {"grounded": None, "error": str(err)}


def lambda_handler(event, context):
    client = boto3.client("bedrock-runtime")
    return check_answer(
        GuardrailJudge(client, os.environ["GUARDRAIL_ID"], os.environ["GUARDRAIL_VERSION"]),
        ModelJudge(client, os.environ["MODEL_ID"]),
        event,
        float(os.environ["LOW"]),
        float(os.environ["HIGH"]),
    )
