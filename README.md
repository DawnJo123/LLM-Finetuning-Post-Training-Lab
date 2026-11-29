# LLM Fine-Tuning & Post-Training Lab

A hands-on laboratory for studying and experimenting with small language models, covering baseline evaluation, fine-tuning, post-training, inference engineering, and model optimization.

The goal is to understand how language models behave, how to evaluate their capabilities, and how to improve their performance through practical experiments.

## Project Overview

This project uses **Qwen3-0.6B** as the initial model for studying small language model (SLM) behavior and optimization.

The first phase establishes a baseline by evaluating the model across six capability categories:

- Instruction Following
- Technical Knowledge
- Reasoning
- Summarization
- Structured Output
- Coding

The evaluation combines automated checks, JSON schema validation, unit tests, and manual rubric-based assessment.

The baseline provides a reference point for future experiments involving fine-tuning, post-training, and inference optimization.

## Model and Experimental Environment

| Component | Specification |
|---|---|
| Model | Qwen3-0.6B |
| Parameters | 596,049,920 (~596M) |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| GPU VRAM | 4 GB |
| Operating System | Windows |
| Python | 3.12.10 |
| PyTorch | 2.10.0+cu126 |
| Transformers | 5.22.2 |
| Accelerate | 1.15.0 |
| CUDA reported by PyTorch build | 12.6 |
| CUDA Toolkit (`nvcc`) | 12.1 |
| Environment / Package Manager | uv |

The model was successfully loaded and executed locally on the GPU.

## Phase 1 — Baseline Inference and Evaluation

### 1. Evaluation Dataset

A custom evaluation dataset containing **31 test cases** was created.

| Category | Number of Examples | Evaluation Method |
|---|---:|---|
| Instruction Following | 5 | Rule-based |
| Technical Knowledge | 6 | Manual rubric |
| Reasoning | 5 | Manual rubric |
| Summarization | 5 | Manual rubric |
| Structured Output | 5 | JSON schema validation |
| Coding | 5 | Unit tests |
| **Total** | **31** | |

Each example contains a task identifier, category, evaluation method, and the relevant evaluation criteria or configuration.

### 2. Evaluation Methodology

Different capabilities require different evaluation approaches. The benchmark therefore uses multiple evaluation methods rather than relying on a single metric.

#### Rule-Based Evaluation

Used for instruction-following tasks.

Checks include:
- Required content or phrases.
- Forbidden terms.
- Maximum word counts.
- Bullet-point constraints.
- Required headings.
- Minimum table row counts.
- Code-only and no-extra-text constraints.

#### JSON Schema Evaluation

Used to assess structured output generation.

Validates:
- JSON parsing.
- Expected object and array structures.
- Required keys.
- Field data types.
- Allowed values.
- Numeric ranges.
- Array length and item requirements.

#### Unit-Test-Based Evaluation

Used for coding tasks.

The generated Python code is extracted and executed against predefined test cases. The evaluator checks whether the implementation produces the expected results.

#### Manual Rubric-Based Evaluation

Used for technical knowledge, reasoning, and summarization.

Each response is assessed against predefined criteria. Every criterion receives a pass or fail, and the normalized score is calculated from the proportion of criteria satisfied.

### 3. Evaluation Pipeline

The evaluation workflow follows this sequence:

1. Load and validate the evaluation dataset.
2. Load the Qwen3-0.6B model.
3. Generate a response for each evaluation prompt.
4. Route the response to the appropriate evaluator.
5. Record the model response and evaluation results.
6. Consolidate automated and manually reviewed scores.
7. Calculate category-level and overall benchmark scores.

The benchmark runner loads the model once and processes the evaluation examples.

## Baseline Evaluation Results

**Overall benchmark score: 74.41%**

This is a **macro-averaged task score**, not the model's classification accuracy. Each of the six evaluation categories contributes equally to the overall score, regardless of the number of examples in that category.

### Category-Level Results

| Category | Score | Evaluation |
|---|---:|---|
| Instruction Following | 100% | Rule-based |
| Technical Knowledge | 69.44% | Manual rubric |
| Reasoning | 60% | Manual rubric |
| Summarization | 87% | Manual rubric |
| Structured Output | 40% | JSON schema |
| Coding | 90% | Unit tests |
| **Overall** | **74.41%** | **Macro average** |

### Individual Evaluation Results

#### Instruction Following

| Test | Score |
|---|---:|
| IF-001 | 1.00 |
| IF-002 | 1.00 |
| IF-003 | 1.00 |
| IF-004 | 1.00 |
| IF-005 | 1.00 |

Category average: **1.00**

#### Technical Knowledge

| Test | Score |
|---|---:|
| TECH-001 | 0.33 |
| TECH-002 | 1.00 |
| TECH-003 | 1.00 |
| TECH-004 | 0.50 |
| TECH-005 | 1.00 |
| TECH-006 | 0.33 |

Category average: **0.6944**

#### Reasoning

| Test | Score |
|---|---:|
| REAS-001 | 1.00 |
| REAS-002 | 0.50 |
| REAS-003 | 0.00 |
| REAS-004 | 1.00 |
| REAS-005 | 0.50 |

Category average: **0.60**

#### Summarization

| Test | Score |
|---|---:|
| SUM-001 | 0.75 |
| SUM-002 | 1.00 |
| SUM-003 | 0.60 |
| SUM-004 | 1.00 |
| SUM-005 | 1.00 |

Category average: **0.87**

#### Structured Output

| Test | Score |
|---|---:|
| STRUCT-001 | 1.00 |
| STRUCT-002 | 1.00 |
| STRUCT-003 | 0.00 |
| STRUCT-004 | 0.00 |
| STRUCT-005 | 0.00 |

Category average: **0.40**

#### Coding

| Test | Score |
|---|---:|
| CODE-001 | 0.50 |
| CODE-002 | 1.00 |
| CODE-003 | 1.00 |
| CODE-004 | 1.00 |
| CODE-005 | 1.00 |

Category average: **0.90**

The coding evaluation passed 16 out of 18 individual test cases.

### 4. Results and Observations

The baseline evaluation highlights differences in model performance across capability categories.

- **Instruction Following:** The model performed well on the tested formatting and instruction constraints.
- **Technical Knowledge:** Performance was inconsistent. The model demonstrated understanding of several ML concepts but made mistakes in areas such as stochastic gradient descent, dropout behavior, and loss interpretation.
- **Reasoning:** The model handled several numerical and conceptual problems correctly but struggled with data leakage identification and convolution output-shape calculations.
- **Summarization:** The model generally preserved important information and followed the requested summary formats.
- **Structured Output:** The model passed two of five schema-validation tasks, indicating room for improvement in reliable structured generation.
- **Coding:** The model passed most coding tasks but failed one task involving duplicate removal across non-adjacent elements.

These results provide an initial capability profile for Qwen3-0.6B under this particular evaluation setup.

## Technical Implementation

The project uses a modular evaluation pipeline.

Key components include:

- **Dataset Loader (`src/evaluation/dataset.py`)** — Loads and validates the JSONL evaluation dataset, including required fields, categories, evaluation methods, and duplicate identifiers.
- **Rule-Based Evaluator (`src/evaluation/rule_based.py`)** — Performs deterministic checks for instruction-following constraints.
- **JSON Schema Evaluator (`src/evaluation/json_schema.py`)** — Validates structured model responses against predefined schema requirements.
- **Evaluation Pipeline (`src/evaluation/pipeline.py`)** — Routes responses to the appropriate evaluation method.
- **Benchmark Runner (`src/evaluation/run_benchmark.py`)** — Loads the model, generates responses, invokes evaluation, and saves benchmark results.

The evaluation results are stored in JSONL format, retaining the generated responses and associated evaluation information.

## Current Limitations

This baseline experiment has several limitations:

- The evaluation dataset contains only 31 examples and is not sufficient to establish broad model capability.
- Manual rubric-based evaluation involves some degree of evaluator judgment.
- Rule-based evaluation checks predefined conditions and cannot fully assess semantic correctness.
- Passing unit tests does not guarantee that generated code is correct for every possible input.
- The overall benchmark score is specific to this dataset and evaluation methodology.
- No comparative evaluation against larger models has been performed yet.
- No fine-tuning or post-training improvements have been measured at this stage.

The reported overall score should therefore be interpreted as an experimental baseline, not as a general measure of model quality.

## Future Work

The next stages of the laboratory will explore:

### Inference Engineering

- Tokenization and generation internals.
- Prefill and decode stages.
- KV caching.
- Latency and throughput measurement.
- Memory optimization and batching.
- Quantization and profiling.

### Fine-Tuning and Post-Training

- Supervised fine-tuning (SFT).
- Parameter-efficient fine-tuning (LoRA/QLoRA).
- Dataset preparation and quality.
- Training configuration and optimization.
- Evaluation of fine-tuned models against the baseline.

### Model Evaluation

- Improving evaluation datasets.
- Expanding automated evaluation.
- Comparing baseline and fine-tuned model performance.
- Measuring quality, latency, and memory trade-offs.

## Repository

GitHub: [LLM-Finetuning-Post-Training-Lab](https://github.com/DawnJo123/LLM-Finetuning-Post-Training-Lab)

---

**Project Status:** Phase 1 — Baseline Inference and Evaluation completed.

The next phase will focus on understanding and experimentally applying inference engineering concepts before moving into model fine-tuning and post-training.
