
import json
from pathlib import Path

from src.evaluation.dataset import load_evaluation_dataset
from src.evaluation.pipeline import evaluate_response
from src.inference.generator import QwenGenerator


DATASET_PATH = "data/evaluation/baseline_eval.jsonl"
OUTPUT_PATH = "outputs/baseline_results.jsonl"


def main():
    # Load evaluation dataset
    dataset = load_evaluation_dataset(DATASET_PATH)

    print(f"Loaded {len(dataset)} evaluation examples.")

    # Load model once
    generator = QwenGenerator()

    output_path = Path(OUTPUT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    completed = 0
    pending = 0

    with output_path.open("w", encoding="utf-8") as file:

        for index, example in enumerate(dataset, start=1):

            print(
                f"\n[{index}/{len(dataset)}] "
                f"Evaluating {example['id']}..."
            )

            # Generate model response
            response = generator.generate(
                example["prompt"]
            )

            # Evaluate response
            result = evaluate_response(
                example,
                response,
            )

            # Preserve the raw model response for analysis.
            result["response"] = response

            # Save each result as JSONL
            file.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

            if result["status"] == "completed":
                completed += 1
                print(f"Status: Completed | Score: {result['score']:.2f}")

            else:
                pending += 1
                print("Status: Pending manual review")

    print("\n" + "=" * 50)
    print("BASELINE EVALUATION SUMMARY")
    print("=" * 50)
    print(f"Total examples: {len(dataset)}")
    print(f"Automatically evaluated: {completed}")
    print(f"Pending manual review: {pending}")
    print(f"Results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
