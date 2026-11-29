
import json

from src.evaluation.dataset import load_evaluation_dataset
from src.evaluation.coding import evaluate_coding


def main():
    dataset = load_evaluation_dataset(
        "data/evaluation/baseline_eval.jsonl"
    )

    with open(
        "outputs/baseline_results.jsonl",
        "r",
        encoding="utf-8",
    ) as file:
        results = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    saved_results = {
        result["id"]: result
        for result in results
    }

    coding_examples = [
        example for example in dataset
        if example["category"] == "coding"
    ]

    for example in coding_examples:
        saved = saved_results[example["id"]]

        result = evaluate_coding(
            saved["response"],
            example["evaluation"],
        )

        print(
            f"{example['id']} | "
            f"Passed: {result['passed']} | "
            f"Score: {result['score']:.2f} | "
            f"Tests: {result['passed_checks']}/"
            f"{result['total_checks']}"
        )

        for check in result["checks"]:
            status = "PASS" if check["passed"] else "FAIL"
            print(f"  Test {check['test_case']}: {status}")

            if not check["passed"]:
                print(f"    Details: {check}")


if __name__ == "__main__":
    main()
