
from src.evaluation.dataset import load_evaluation_dataset
from src.evaluation.pipeline import evaluate_response


def main():
    dataset = load_evaluation_dataset(
        "data/evaluation/baseline_eval.jsonl"
    )

    # Test a rule-based example.
    example = next(
        item for item in dataset
        if item["id"] == "IF-001"
    )

    sample_response = """- Machine learning learns patterns from data.
- Deep learning uses neural networks.
- Training adjusts model parameters."""

    result = evaluate_response(
        example,
        sample_response,
    )

    print("RULE-BASED TEST")
    print(result)

    # Test a rubric example.
    example = next(
        item for item in dataset
        if item["id"] == "TECH-001"
    )

    sample_response = (
        "Gradient descent calculates gradients using the "
        "entire dataset. SGD calculates gradients using "
        "individual examples."
    )

    result = evaluate_response(
        example,
        sample_response,
    )

    print("\nRUBRIC TEST")
    print(result)


if __name__ == "__main__":
    main()
