"""
Applies the trained model to generate predictions on new data.

Usage:
    python predict.py --data data/hidden_test.csv --model model.json --output predictions.csv
"""

import argparse
import json
import sys

import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Generate predictions using the model config.")
    parser.add_argument("--data", type=str, default="data/hidden_test.csv", help="Path to input CSV")
    parser.add_argument("--model", type=str, default="model.json", help="Path to model config")
    parser.add_argument("--output", type=str, default="data/predictions.csv", help="Path to save predictions")
    return parser.parse_args()


def main():
    args = parse_args()

    try:
        with open(args.model) as f:
            config = json.load(f)
    except FileNotFoundError:
        print(f"Error: model config not found at {args.model}. Run train.py first.", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(args.data)
    print(f"Loaded {len(df)} samples from {args.data}")

    features = config["features"]
    missing = [f["name"] for f in features if f["name"] not in df.columns]
    if missing:
        print(f"Error: missing required features: {missing}", file=sys.stderr)
        sys.exit(1)

    predictions = sum(df[f["name"]] ** f["power"] for f in features)

    result = pd.DataFrame({"target": predictions})
    result.to_csv(args.output, index=False)
    print(f"Saved {len(result)} predictions to {args.output}")


if __name__ == "__main__":
    main()
