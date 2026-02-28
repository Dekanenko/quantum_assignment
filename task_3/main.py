"""Demo script showing DigitClassifier usage with all three algorithms."""

import numpy as np
from sklearn.datasets import fetch_openml

from digit_classifier import DigitClassifier


def load_sample_image() -> tuple[np.ndarray, int]:
    """Return a single MNIST image (28x28x1) and its true label."""
    X, y = fetch_openml(
        "mnist_784", version=1, return_X_y=True, as_frame=False, parser="liac-arff"
    )
    image = X[0].reshape(28, 28, 1).astype(np.float32)
    label = int(y[0])
    return image, label


def main() -> None:
    image, true_label = load_sample_image()
    print(f"True label: {true_label}\n")

    for algo in DigitClassifier.available_algorithms():
        clf = DigitClassifier(algorithm=algo)
        prediction = clf.predict(image)
        print(f"[{algo:>4}] predicted: {prediction}")

    # --- Demonstrate train() raises NotImplementedError ---
    print("\n--- train() raises NotImplementedError ---")
    clf = DigitClassifier(algorithm="rand")
    try:
        clf.train()
    except NotImplementedError as exc:
        print(f"Caught: {exc}")

    # --- Demonstrate input validation ---
    print("\n--- Input validation ---")
    try:
        clf.predict(np.zeros((10, 10)))
    except ValueError as exc:
        print(f"Caught: {exc}")

    # --- Demonstrate register() for extensibility ---
    print("\n--- Registering a custom algorithm ---")
    from classifiers import DigitClassificationInterface

    class ConstantClassifier(DigitClassificationInterface):
        """Always predicts 0 — minimal example of a custom model."""

        def _preprocess(self, image: np.ndarray) -> np.ndarray:
            return image

        def predict(self, image: np.ndarray) -> int:
            self._validate_input(image)
            return 0

    DigitClassifier.register("const", ConstantClassifier)
    clf = DigitClassifier(algorithm="const")
    print(f"[const] predicted: {clf.predict(image)}")
    print(f"Available algorithms: {DigitClassifier.available_algorithms()}")
    print(f"repr: {clf!r}")


if __name__ == "__main__":
    main()
