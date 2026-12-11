"""Classical filters to beat. A learned model is only worth its cost if it
does better than a filter with one parameter.

Each filter's parameter is chosen on the VALIDATION split, separately for each
dose, by mean PSNR. That favours the filters: they are told the dose, while a
network is one fixed model for all doses.
"""
import numpy as np
import torch
from scipy import ndimage

from .metrics import psnr_db


def gaussian_filter(images: torch.Tensor, sigma: float) -> torch.Tensor:
    x = images.numpy()
    return torch.from_numpy(ndimage.gaussian_filter(x, sigma=(0, 0, sigma, sigma), mode="nearest")).clamp(0, 1)


def median_filter(images: torch.Tensor, size: int) -> torch.Tensor:
    x = images.numpy()
    return torch.from_numpy(ndimage.median_filter(x, size=(1, 1, size, size), mode="nearest")).clamp(0, 1)


FILTERS = {"gaussian": gaussian_filter, "median": median_filter}


def tune(filter_name: str, candidates: list, degraded_val: torch.Tensor, clean_val: torch.Tensor):
    """Return (best parameter, its mean validation PSNR)."""
    assert len(candidates) > 0
    scores = [float(psnr_db(FILTERS[filter_name](degraded_val, c), clean_val).mean()) for c in candidates]
    best = int(np.argmax(scores))
    return candidates[best], scores[best]
