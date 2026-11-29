
from src.evaluation.rule_based import evaluate_rule_based
from src.evaluation.json_schema import evaluate_json_schema
from src.evaluation.coding import evaluate_coding
from src.evaluation.rubric import evaluate_rubric


def evaluate_response(
    example: dict,
    response: str,
    criterion_scores: list[bool] | None = None,
) -> dict:
    """Route a model response to the appropriate evaluator."""

    evaluation = example["evaluation"]
    method = evaluation["method"]

    if method == "rule_based":
        result = evaluate_rule_based(
            response,
            evaluation["checks"],
        )

    elif method == "json_schema":
        result = evaluate_json_schema(
            response,
            evaluation,
        )

    elif method == "unit_tests":
        result = evaluate_coding(
            response,
            evaluation,
        )

    elif method == "rubric":

        if criterion_scores is None:
            return {
                "id": example["id"],
                "category": example["category"],
                "method": method,
                "status": "pending_manual_review",
                "response": response,
                "criteria": evaluation["criteria"],
            }

        result = evaluate_rubric(
            evaluation,
            criterion_scores,
        )

    else:
        raise ValueError(
            f"Unsupported evaluation method: {method}"
        )

    return {
        "id": example["id"],
        "category": example["category"],
        "method": method,
        "status": "completed",
        **result,
    }
