import random

import numpy as np

from .interface import DigitClassificationInterface

_CROP_SIZE = 10


class RandomClassifier(DigitClassificationInterface):
    """MNIST 'classifier' that returns a random digit.

    The image is center-cropped to a 10x10 numpy array as specified,
    but the prediction is simply a uniform random integer in [0, 9].
    Input: 28x28x1 numpy array.
    """

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            image = image[:, :, 0]
        h, w = image.shape
        top = (h - _CROP_SIZE) // 2
        left = (w - _CROP_SIZE) // 2
        return image[top : top + _CROP_SIZE, left : left + _CROP_SIZE]

    def predict(self, image: np.ndarray) -> int:
        self._validate_input(image)
        _ = self._preprocess(image)
        return random.randint(0, 9)
