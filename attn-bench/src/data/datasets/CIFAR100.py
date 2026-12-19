import pickle
from pathlib import Path
from typing import Any, override

import numpy as np
from numpy.typing import NDArray

from src.data.datasets.BaseDataset import BaseDataset


def _unpickle(path: Path) -> dict[bytes, Any]:
    with open(path, "rb") as f:
        return pickle.load(f, encoding="bytes")


TRAIN_BATCHES = [
    "train",
]
TEST_BATCH = "test"


def _load_batches(root: Path, filenames: list[str]) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    """
    Load and concatenate multiple CIFAR batch files.
    """
    all_images: list[NDArray[np.float32]] = []
    all_labels: list[int] = []

    for name in filenames:
        batch = _unpickle(root / name)

        raw: NDArray[np.uint8] = batch[b"data"]
        labels: list[int] = batch[b"fine_labels"]

        images = raw.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.float32) / 255.0

        all_images.append(images)
        all_labels.extend(labels)

    images_np = np.concatenate(all_images, axis=0)
    labels_np = np.array(all_labels, dtype=np.int64)
    return images_np, labels_np


class CIFAR100(BaseDataset):
    _SPLIT_FILES = {
        "train": TRAIN_BATCHES,
        "val": [TEST_BATCH],
        "test": [TEST_BATCH],
    }

    @override
    def _load_samples(self) -> None:
        root = Path(self.root) / "CIFAR-100"
        filenames = self._SPLIT_FILES[self.split]
        self._images, self._labels = _load_batches(root, filenames)
