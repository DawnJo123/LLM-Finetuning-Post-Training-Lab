
from src.inference.generator import QwenGenerator


def main():
    generator = QwenGenerator()

    prompt = (
        "Explain the difference between machine learning "
        "and deep learning in three bullet points."
    )

    print("\nGenerating response...\n")

    response = generator.generate(prompt)

    print("=" * 50)
    print("MODEL RESPONSE")
    print("=" * 50)
    print(response)


if __name__ == "__main__":
    main()
