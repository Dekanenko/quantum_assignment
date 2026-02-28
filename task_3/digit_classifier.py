from __future__ import annotations

from typing import Any, Dict, Type

import numpy as np

from classifiers import (
    CNNClassifier,
    DigitClassificationInterface,
    RandomClassifier,
    RFClassifier,
)


class DigitClassifier:
    """Unified facade for MNIST digit classification.

    Accepts an algorithm name and delegates to the corresponding
    concrete classifier, keeping the public API identical regardless
    of the underlying model.

    New algorithms can be added at runtime via ``register()``, satisfying
    the Open/Closed Principle.
    """

    _registry: Dict[str, Type[DigitClassificationInterface]] = {
        "cnn": CNNClassifier,
        "rf": RFClassifier,
        "rand": RandomClassifier,
    }

    def __init__(self, algorithm: str) -> None:
        cls = self._registry.get(algorithm)
        if cls is None:
            supported = ", ".join(sorted(self._registry))
            raise ValueError(
                f"Unknown algorithm '{algorithm}'. "
                f"Supported values: {supported}"
            )
        self._algorithm_name = algorithm
        self._model: DigitClassificationInterface = cls()

    @classmethod
    def register(cls, name: str, model_cls: Type[DigitClassificationInterface]) -> None:
        """Register a new classifier under the given algorithm name.

        Raises TypeError if *model_cls* does not implement
        DigitClassificationInterface.
        """
        if not issubclass(model_cls, DigitClassificationInterface):
            raise TypeError(
                f"{model_cls.__name__} must implement DigitClassificationInterface"
            )
        if name in cls._registry:
            raise ValueError(
                f"Algorithm '{name}' is already registered "
                f"({cls._registry[name].__name__})"
            )
        cls._registry[name] = model_cls

    def train(self, *args: Any, **kwargs: Any) -> None:
        self._model.train(*args, **kwargs)

    def predict(self, image: np.ndarray) -> int:
        """Classify a 28x28x1 grayscale image and return a digit 0-9."""
        return self._model.predict(image)

    @property
    def algorithm(self) -> str:
        return self._algorithm_name

    @classmethod
    def available_algorithms(cls) -> list[str]:
        return sorted(cls._registry)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(algorithm='{self._algorithm_name}')"
