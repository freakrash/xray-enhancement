"""Loading PneumoniaMNIST (224x224) as clean reference images.

The diagnostic labels are not used: this project restores images, it does not
classify them.

Array conventions:
  on disk   uint8   (N, 224, 224), values 0..255, bright = dense tissue
  in memory uint8   (N, 1, 224, 224) torch tensor (kept as uint8 to save RAM)
  for use   float32 (N, 1, 224, 224) in [0, 1], via to_float()
"""
import hashlib
from pathlib import Path

import numpy as np
import torch

SPLITS = ("train", "val", "test")


def load_splits(data_cfg: dict, splits=SPLITS) -> dict:
    """Read the requested official splits. train.py asks only for train and
    val, so the test images cannot leak into model selection."""
    path = Path(data_cfg["path"])
    digest = hashlib.md5(path.read_bytes()).hexdigest()
    assert digest == data_cfg["md5"], f"{path} has md5 {digest}, expected {data_cfg['md5']}"
    size, out = data_cfg["image_size"], {}
    with np.load(path, allow_pickle=False) as npz:
        for split in splits:
            assert split in SPLITS, split
            images = npz[f"{split}_images"]
            n = data_cfg["expected_counts"][split]
            assert images.shape == (n, size, size) and images.dtype == np.uint8, f"{split}: {images.shape} {images.dtype}"
            out[split] = torch.from_numpy(images.copy()).unsqueeze(1)
    return out


def to_float(images_u8: torch.Tensor) -> torch.Tensor:
    assert images_u8.dtype == torch.uint8 and images_u8.ndim == 4 and images_u8.shape[1] == 1
    return images_u8.float() / 255.0
