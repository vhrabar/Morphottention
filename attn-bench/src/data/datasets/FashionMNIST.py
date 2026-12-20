from pathlib import Path
from typing import Any, override

import numpy as np
from datasets import load_from_disk
from numpy.typing import NDArray

from src.data.datasets.BaseDataset import BaseDataset


def _load_split(root: Path, hf_split: str) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
    """
    Load a single FashionMNIST split from the HF datasets directory.
    """
    ds: Any = load_from_disk(str(root))[hf_split]

    images = np.stack([np.asarray(img, dtype=np.uint8) for img in ds["image"]], axis=0)
    labels = np.asarray(ds["label"], dtype=np.int64)
    return images, labels


class FashionMNIST(BaseDataset):
    _SPLIT_MAP = {
        "train": "train",
        "val": "test",
        "test": "test",
    }

    @override
    def _load_samples(self) -> None:
        root = Path(self.root) / "FashionMNIST" / "data"
        hf_split = self._SPLIT_MAP[self.split]
        self._images, self._labels = _load_split(root, hf_split)
