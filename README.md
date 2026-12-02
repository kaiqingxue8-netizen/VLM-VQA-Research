# Vision-Language Model Performance in Visual Question Answering

## 1. Project Overview

This project investigates the Visual Question Answering (VQA) performance of the vision-language model **SmolVLM2-2.2B-Instruct**.

The study examines:
- Baseline VQA performance.
- The effects of different prompting strategies.
- Model robustness to reduced image resolution and image blurring.
- Answer consistency across experimental conditions.
- Common model errors and potential hallucinations.

Experiments were conducted using a selected subset of 400 image-question pairs from the VQAv2 validation dataset.

## 2. Model and Dataset

**Model:** `HuggingFaceTB/SmolVLM2-2.2B-Instruct`

**Dataset:** VQAv2 Validation

**Dataset size:** 400 image-question pairs.

**Image source:** MS COCO 2014 Validation images.

The 400 questions were selected using a fixed random seed of 42.

The prepared dataset contains:
- Question ID
- Image ID
- Image path
- Question
- Ten reference answers
- Multiple-choice answer

### Dataset files

- `data/prepared_dataset.json` – prepared dataset containing 400 examples.
- `data/selected_questions.json` – selected VQA questions.
- `data/images/` – 396 unique COCO validation images.

There are 396 images because some images are associated with multiple questions.

The original VQAv2 question and annotation files are not included. The prepared dataset and corresponding images are provided so that the experiments can be reproduced without repeating dataset preparation.

## 3. Experimental Methods

### 3.1 Baseline Evaluation

The model was evaluated on all 400 image-question pairs using the original question as the prompt.

Performance was measured using a VQA-style leave-one-annotator-out scoring method with answer normalization.

### 3.2 Prompting Experiment

Three prompting strategies were compared:

- **Direct:** A basic instruction to answer the question.
- **Concise:** An instruction requesting a short and concise answer.
- **Structured:** An instruction encouraging examination of relevant visual evidence before providing an answer.

All three strategies used the same 400 examples and model.

### 3.3 Visual Robustness Experiment

The concise prompting strategy was used to investigate the effect of image quality.

Three image conditions were compared:

- **Original:** Unmodified images.
- **Low resolution:** Images downscaled to one-quarter of their original width and height, then resized to their original dimensions using bicubic interpolation.
- **Blurred:** Images processed using Gaussian blur with a radius of 2.0.

### 3.4 Paired Statistical Analysis

Paired comparisons were conducted using the same question IDs across experimental conditions.

The analysis included:
- Paired bootstrap confidence intervals (95%, 10,000 iterations).
- Paired sign-flip permutation tests (10,000 iterations).
- Holm adjustment for multiple comparisons.
- Answer consistency between experimental conditions.
- Accuracy across Yes/No, Number and Other question categories.

Question categories were assigned using question wording rather than official VQAv2 category labels.

### 3.5 Error and Hallucination Analysis

Twenty incorrect examples were randomly sampled from the concise prompting results using seed 42.

The examples were examined and grouped into error categories, including:
- Contextual interpretation
- Object recognition
- Attribute recognition
- Spatial relationships
- Counting
- Fine-grained recognition
- Scoring and normalization differences

The analysis also examined whether incorrect answers provided evidence of unsupported visual claims. Incorrect answers were not automatically classified as hallucinations.

## 4. Experimental Results

### 4.1 Baseline

| Metric | Result |
|---|---:|
| Total examples | 400 |
| VQA accuracy | 20.50% |
| Average inference time | 7.30 seconds |
| Fully correct | 76 |
| Partially correct | 12 |
| Zero score | 312 |

### 4.2 Prompting Experiment

| Strategy | VQA accuracy |
|---|---:|
| Direct | 67.40% |
| Concise | 77.78% |
| Structured | 75.68% |

Concise prompting achieved the highest accuracy, improving performance by approximately 10.38 percentage points compared with direct prompting.

### 4.3 Visual Robustness Experiment

| Image condition | VQA accuracy | Change from original |
|---|---:|---:|
| Original | 77.78% | — |
| Low resolution | 72.53% | -5.25 percentage points |
| Blurred | 72.28% | -5.50 percentage points |

Both image degradation conditions reduced model performance.

### 4.4 Paired Statistical Analysis

| Comparison | Accuracy difference | Holm-adjusted p-value |
|---|---:|---:|
| Concise vs Direct | +10.375 pp | 0.0005 |
| Structured vs Direct | +8.275 pp | 0.0005 |
| Structured vs Concise | -2.100 pp | 0.13309 |
| Low resolution vs Original | -5.250 pp | 0.0016 |
| Blurred vs Original | -5.500 pp | 0.0006 |

The paired analysis found statistically significant improvements for concise and structured prompting compared with direct prompting. The difference between concise and structured prompting was not statistically significant.

Both image degradation conditions produced statistically significant decreases in accuracy.

## 5. Repository Structure

```text
VLM-VQA-Research/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── download_vqa_images.py
│   ├── prepare_dataset.py
│   ├── run_baseline.py
│   ├── evaluate_baseline.py
│   ├── run_prompt_experiment.py
│   ├── evaluate_prompt_experiment.py
│   ├── run_robustness_experiment.py
│   ├── evaluate_robustness.py
│   ├── paired_analysis.py
│   ├── test_model.py
│   ├── test_baseline_small.py
│   └── test_evaluate_baseline_small.py
├── data/
│   ├── prepared_dataset.json
│   ├── selected_questions.json
│   └── images/
├├── results/
│   ├── baseline/
│   │   ├── baseline_evaluation.csv
│   │   ├── baseline_predictions.jsonl
│   │   ├── baseline_summary.json
│   │   ├── test_evaluation.csv
│   │   ├── test_predictions.jsonl
│   │   └── test_summary.json
│   ├── prompting/
│   ├── robustness/
│   ├── paired_analysis/
│   └── error_analysis/
```

## 6. Installation

The experiments were developed using Python 3.11.9.

Create and activate a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## 7. Running the Experiments

Run commands from the project root directory.

done### Prepare the dataset

Before running the preparation scripts, obtain the VQAv2 validation question and annotation files.

Place them in the following locations:

data/
├── questions/
│   └── v2_OpenEnded_mscoco_val2014_questions.json
└── annotations/
    └── v2_mscoco_val2014_annotations.json

Run the following commands from the project root:

```bash
python src/download_vqa_images.py
python src/prepare_dataset.py

### Run baseline evaluation

```bash
python src/run_baseline.py
python src/evaluate_baseline.py
```

### Run prompting experiments

```bash
python src/run_prompt_experiment.py
python src/evaluate_prompt_experiment.py
```

### Run visual robustness experiments

```bash
python src/run_robustness_experiment.py
python src/evaluate_robustness.py
```

### Run paired statistical analysis

```bash
python src/paired_analysis.py
```

The error-analysis sample and contact sheet are provided in `results/error_analysis/`.

## 8. Results and Output Files

Machine-readable experimental results are stored in the `results/` directory.

| Folder | Contents |
|---|---|
| `results/baseline/` | Baseline predictions and evaluation |
| `results/prompting/` | Predictions and comparison across prompt strategies |
| `results/robustness/` | Predictions and image-quality comparisons |
| `results/paired_analysis/` | Paired statistical comparisons, category performance and answer consistency |
| `results/error_analysis/` | Twenty-example error sample and image contact sheet |

Prediction files are stored in JSONL format, while evaluation summaries and comparison tables are stored in CSV and JSON formats.

## 9. Reproducibility and Limitations

All experiments used the same selected 400 image-question pairs. Model generation used deterministic decoding (`do_sample=False`) with a maximum of 50 new tokens.

The experiments used the following environment:

- Python 3.11.9
- PyTorch 2.15.0
- Torchvision 0.29.2
- Transformers 5.24.1
- Accelerate 1.16.0
- Pillow 13.0.0
- NumPy 2.4.6
- tqdm 4.70.1
- num2words 0.5.14

The model was run using the Apple MPS backend.

The dataset is a 400-example subset of VQAv2 and may not represent the full dataset distribution. Question categories were assigned using question wording and are not official VQAv2 categories.

The evaluation uses a VQA-style leave-one-annotator-out scoring implementation with basic answer normalization. It is an approximation and not the official VQAv2 evaluation script.

The results therefore describe performance on the selected subset and experimental setup rather than general performance across all visual question-answering tasks.
