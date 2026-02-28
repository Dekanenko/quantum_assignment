# Task 2: Regression on Tabular Data

## Overview

Regression task on a synthetic dataset with 53 anonymized features and a continuous target.

Through exploratory data analysis, the exact data-generating formula was discovered:

```
target = feature_6² + feature_7
```

Only 2 out of 53 features carry signal. The remaining 51 are noise. See `data_exploration.ipynb` for the full analysis.

## Project Structure

```
├── data/
│   ├── train.csv              # Training data (90,000 samples)
│   ├── hidden_test.csv        # Test data (10,000 samples)
│   └── predictions.csv        # Predictions for hidden_test.csv
├── data_exploration.ipynb     # EDA notebook
├── train.py                   # Formula validation & model export
├── predict.py                 # Inference on new data
├── model.json                 # Exported model config
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

### Data

The raw datasets (`train.csv`, `hidden_test.csv`) are **not included** in the
repository due to their size. Place them in the `data/` directory before
running the scripts:

```
data/
├── train.csv          # provided by the assignee
├── hidden_test.csv    # provided by the assignee
└── predictions.csv    # included — generated output
```

## Usage

### Training (formula validation)

```bash
python train.py --data data/train.csv --output model.json
```

Validates the discovered formula against training data and saves the model configuration. Expected RMSE: ~1e-15 (floating-point precision).

### Inference

```bash
python predict.py --data data/hidden_test.csv --model model.json --output data/predictions.csv
```

Applies the formula to generate predictions. Requires `model.json` from the training step.
