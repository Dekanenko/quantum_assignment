from abc import ABC, abstractmethod
from typing import Any

import numpy as np

_EXPECTED_SHAPE_2D = (28, 28)
_EXPECTED_SHAPE_3D = (28, 28, 1)


class DigitClassificationInterface(ABC):
    """Abstract interface for MNIST digit classification models.

    All concrete classifiers must implement ``_preprocess`` and ``predict``.
    The ``train`` method intentionally raises ``NotImplementedError`` —
    training is outside the scope of this interface.

    Subclasses inherit ``_validate_input`` which enforces the 28x28x1
    input contract before any model-specific preprocessing takes place.
    """

    def train(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(
            f"Training is not implemented for {self.__class__.__name__}"
        )

    @staticmethod
    def _validate_input(image: np.ndarray) -> None:
        """Ensure *image* is a 28x28 or 28x28x1 numpy array."""
        if not isinstance(image, np.ndarray):
            raise TypeError(
                f"Expected np.ndarray, got {type(image).__name__}"
            )
        if image.shape not in (_EXPECTED_SHAPE_2D, _EXPECTED_SHAPE_3D):
            raise ValueError(
                f"Expected image shape {_EXPECTED_SHAPE_3D} or "
                f"{_EXPECTED_SHAPE_2D}, got {image.shape}"
            )

    @abstractmethod
    def _preprocess(self, image: np.ndarray) -> Any:
        """Transform a raw 28x28x1 image into the format expected by the model."""
        ...

    @abstractmethod
    def predict(self, image: np.ndarray) -> int:
        """Classify a 28x28x1 grayscale image and return a digit 0-9."""
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"
