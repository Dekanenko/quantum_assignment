import numpy as np
import torch
import torch.nn as nn

from .interface import DigitClassificationInterface


class _MNISTConvNet(nn.Module):
    """Lightweight CNN for 28x28 grayscale digit classification."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class CNNClassifier(DigitClassificationInterface):
    """MNIST classifier backed by a PyTorch convolutional neural network.

    The network is instantiated with random weights; predictions are the
    argmax of the raw logits.  Input: 28x28x1 numpy array.
    """

    def __init__(self) -> None:
        self._model = _MNISTConvNet()
        self._model.eval()

    def _preprocess(self, image: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(image.astype(np.float32))
        # Ensure shape is (1, 1, 28, 28) — batch × channels × H × W
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0).unsqueeze(0)
        elif tensor.ndim == 3:
            # (28, 28, 1) -> (1, 1, 28, 28)
            tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        return tensor

    @torch.no_grad()
    def predict(self, image: np.ndarray) -> int:
        self._validate_input(image)
        tensor = self._preprocess(image)
        logits = self._model(tensor)
        return int(torch.argmax(logits, dim=1).item())
