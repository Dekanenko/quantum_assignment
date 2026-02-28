from __future__ import annotations

import logging

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier as _SklearnRF

from .interface import DigitClassificationInterface

logger = logging.getLogger(__name__)

_DEFAULT_SAMPLE_SIZE = 1000


class RFClassifier(DigitClassificationInterface):
    """MNIST classifier backed by a scikit-learn Random Forest.

    Parameters
    ----------
    model : _SklearnRF | None
        An already-fitted ``RandomForestClassifier``.  When *None*
        (the default), a new forest is fitted on a small MNIST subset
        so that ``predict`` is immediately usable.
    n_estimators : int
        Number of trees (only used when *model* is *None*).
    sample_size : int
        Number of MNIST rows used for the initial fit.
    """

    def __init__(
        self,
        model: _SklearnRF | None = None,
        n_estimators: int = 100,
        sample_size: int = _DEFAULT_SAMPLE_SIZE,
    ) -> None:
        if model is not None:
            self._model = model
        else:
            self._model = _SklearnRF(n_estimators=n_estimators, n_jobs=-1)
            self._fit_on_sample(sample_size)

    def _fit_on_sample(self, sample_size: int) -> None:
        logger.info("Fetching MNIST and fitting RF on %d samples...", sample_size)
        X, y = fetch_openml(
            "mnist_784", version=1, return_X_y=True, as_frame=False, parser="liac-arff"
        )
        X_sample = X[:sample_size].astype(np.float32)
        y_sample = y[:sample_size].astype(int)
        self._model.fit(X_sample, y_sample)

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        return image.reshape(1, -1).astype(np.float32)  # (1, 784)

    def predict(self, image: np.ndarray) -> int:
        self._validate_input(image)
        flat = self._preprocess(image)
        return int(self._model.predict(flat)[0])
