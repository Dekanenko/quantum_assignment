# Task 3 — MNIST Classifier (OOP)

A digit classification system built around the **Strategy pattern**.  
`DigitClassifier` accepts an algorithm name and delegates prediction to the
matching concrete model, keeping inputs and outputs uniform regardless of the
underlying implementation.

## Architecture

```
DigitClassificationInterface  (ABC)
├── CNNClassifier              — PyTorch conv-net, input: 28×28×1 tensor
├── RFClassifier               — scikit-learn Random Forest, input: 784-d vector
└── RandomClassifier           — random prediction, input: 10×10 center crop

DigitClassifier                — facade that maps algorithm name → concrete class
```

| Algorithm | Key | Input transformation | Backend |
|-----------|-----|----------------------|---------|
| CNN | `cnn` | reshape to `(1,1,28,28)` tensor | PyTorch |
| Random Forest | `rf` | flatten to `(1,784)` array | scikit-learn |
| Random | `rand` | center-crop to `10×10` | `random.randint` |

### Key design decisions

- **`_preprocess`** is abstract — each model handles its own input conversion.
- **`_validate_input`** is a concrete method on the interface — shared input
  validation (shape, type) without duplication.
- **`train()`** raises `NotImplementedError` by default (per the assignment).
- **`DigitClassifier.register()`** allows new algorithms to be added at
  runtime without modifying existing code (Open/Closed Principle).

## Quick start

```bash
cd task_3
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

## Usage

```python
from digit_classifier import DigitClassifier

clf = DigitClassifier(algorithm="cnn")   # or "rf", "rand"
prediction = clf.predict(image_28x28x1)  # returns int 0-9
```

### Registering a custom model

```python
from classifiers import DigitClassificationInterface

class MyClassifier(DigitClassificationInterface):
    def _preprocess(self, image):
        return image

    def predict(self, image):
        self._validate_input(image)
        return 0

DigitClassifier.register("mine", MyClassifier)
clf = DigitClassifier(algorithm="mine")
```

## Requirements

- Python 3.10+
- numpy, torch, scikit-learn (see `requirements.txt`)
