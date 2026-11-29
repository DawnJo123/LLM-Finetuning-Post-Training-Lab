
from src.evaluation.dataset import load_evaluation_dataset
from src.evaluation.rubric import evaluate_rubric


def main():
    dataset = load_evaluation_dataset(
        "data/evaluation/baseline_eval.jsonl"
    )

    # Test with TECH-001.
    example = next(
        item for item in dataset
        if item["id"] == "TECH-001"
    )

    # Simulate manual assessment.
    criterion_scores = [True, True, False]

    result = evaluate_rubric(
        example["evaluation"],
        criterion_scores,
    )

    print(f"ID: {example['id']}")
    print(f"Passed: {result['passed']}")
    print(f"Score: {result['score']:.2f}")
    print(
        f"Criteria: {result['passed_checks']}/"
        f"{result['total_checks']}"
    )

    for check in result["checks"]:
        status = "PASS" if check["passed"] else "FAIL"
        print(f"{status}: {check['criterion']}")


if __name__ == "__main__":
    main()
