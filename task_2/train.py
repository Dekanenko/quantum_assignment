"""
Validates the discovered formula (target = feature_6² + feature_7) against training data
and exports the model configuration.

Usage:
    python train.py --data data/train.csv --output model.json
"""

import argparse
import json
import sys

import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Validate and export the regression model.")
    parser.add_argument("--data", type=str, default="data/train.csv", help="Path to training CSV")
    parser.add_argument("--output", type=str, default="model.json", help="Path to save model config")
    return parser.parse_args()


def predict(df: pd.DataFrame, config: dict) -> np.ndarray:
    return sum(df[f["name"]] ** f["power"] for f in config["features"])


def main():
    args = parse_args()

    df = pd.read_csv(args.data)
    print(f"Loaded {len(df)} samples from {args.data}")

    if "target" not in df.columns:
        print("Error: training data must contain a 'target' column.", file=sys.stderr)
        sys.exit(1)

    config = {
        "formula": "feature_6^2 + feature_7",
        "features": [
            {"name": "6", "power": 2},
            {"name": "7", "power": 1},
        ],
    }

    predictions = predict(df, config)
    residuals = df["target"] - predictions
    rmse = np.sqrt((residuals**2).mean())
    max_error = residuals.abs().max()

    print(f"RMSE: {rmse:.2e}")
    print(f"Max absolute error: {max_error:.2e}")

    with open(args.output, "w") as f:
        json.dump(config, f, indent=2)

    print(f"Model config saved to {args.output}")


if __name__ == "__main__":
    main()
