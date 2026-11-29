
def evaluate_rubric(
    evaluation: dict,
    criterion_scores: list[bool],
) -> dict:
    """Evaluate an answer using manually assessed rubric criteria."""

    if evaluation.get("method") != "rubric":
        raise ValueError("Evaluation method must be 'rubric'.")

    criteria = evaluation.get("criteria")

    if not isinstance(criteria, list) or not criteria:
        raise ValueError("At least one rubric criterion is required.")

    if len(criterion_scores) != len(criteria):
        raise ValueError(
            f"Expected {len(criteria)} criterion scores, "
            f"received {len(criterion_scores)}."
        )

    if not all(type(score) is bool for score in criterion_scores):
        raise TypeError("Every criterion score must be True or False.")

    checks = []

    for criterion, passed in zip(criteria, criterion_scores):
        checks.append({
            "criterion": criterion,
            "passed": passed,
        })

    passed_count = sum(criterion_scores)
    total_count = len(criteria)

    return {
        "passed": passed_count == total_count,
        "score": passed_count / total_count,
        "passed_checks": passed_count,
        "total_checks": total_count,
        "checks": checks,
    }
