from pathlib import Path
from typing import override

import numpy as np
from numpy.typing import NDArray

from src.data.datasets.BaseDataset import BaseDataset


def _load_split(root: Path, x_name: str, y_name: str) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
    """
    Load a single STL10 split from raw binary files.
    """
    raw = np.fromfile(root / x_name, dtype=np.uint8)
    images = raw.reshape(-1, 3, 96, 96).transpose(0, 3, 2, 1)

    labels = np.fromfile(root / y_name, dtype=np.uint8).astype(np.int64) - 1
    return images, labels


class STL10(BaseDataset):
    _SPLIT_FILES = {
        "train": ("train_X.bin", "train_y.bin"),
        "val": ("test_X.bin", "test_y.bin"),
        "test": ("test_X.bin", "test_y.bin"),
    }

    @override
    def _load_samples(self) -> None:
        root = Path(self.root) / "STL10"
        x_name, y_name = self._SPLIT_FILES[self.split]
        self._images, self._labels = _load_split(root, x_name, y_name)
