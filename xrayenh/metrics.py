"""Full-reference image quality. Both take images (N,1,H,W) in [0,1] and
return one float64 value per image.

  psnr_db  pixel fidelity in decibels, peak value 1.0. +3 dB = half the squared error.
  ssim     structural similarity (Wang et al. 2004), 1.0 = identical.

Neither says whether a restored image is diagnostically better; both only
measure closeness to the clean reference.
"""
import numpy as np
import torch
from scipy import ndimage

_SSIM_WINDOW, _SSIM_SIGMA = 11, 1.5  # the constants from Wang et al. (2004)
SSIM_C1, SSIM_C2 = 0.01**2, 0.03**2  # for a data range of 1.0


def _prep(pred, target):
    assert pred.shape == target.shape and pred.ndim == 4 and pred.shape[1] == 1, (pred.shape, target.shape)
    return pred.detach().cpu().double().clamp(0, 1), target.detach().cpu().double().clamp(0, 1)


def psnr_db(pred, target) -> torch.Tensor:
    pred, target = _prep(pred, target)
    mse = ((pred - target) ** 2).flatten(1).mean(dim=1)
    return 10 * torch.log10(1.0 / mse.clamp(min=1e-12))


def _gaussian_blur_valid(x: np.ndarray) -> np.ndarray:
    """11x11 Gaussian window as two 1-D passes, keeping only pixels whose
    whole window lies inside the image (no padding artefacts)."""
    coords = np.arange(_SSIM_WINDOW, dtype=np.float64) - _SSIM_WINDOW // 2
    g = np.exp(-(coords**2) / (2 * _SSIM_SIGMA**2))
    g /= g.sum()
    half = _SSIM_WINDOW // 2
    out = ndimage.correlate1d(ndimage.correlate1d(x, g, axis=2, mode="constant"), g, axis=3, mode="constant")
    return out[:, :, half:-half, half:-half]


def ssim(pred, target) -> torch.Tensor:
    pred, target = _prep(pred, target)
    assert min(pred.shape[2:]) >= _SSIM_WINDOW
    p, t = pred.numpy(), target.numpy()
    mu_p, mu_t = _gaussian_blur_valid(p), _gaussian_blur_valid(t)
    var_p = _gaussian_blur_valid(p * p) - mu_p**2
    var_t = _gaussian_blur_valid(t * t) - mu_t**2
    cov = _gaussian_blur_valid(p * t) - mu_p * mu_t
    ssim_map = ((2 * mu_p * mu_t + SSIM_C1) * (2 * cov + SSIM_C2)) / (
        (mu_p**2 + mu_t**2 + SSIM_C1) * (var_p + var_t + SSIM_C2)
    )
    return torch.from_numpy(ssim_map.reshape(len(p), -1).mean(axis=1))


METRICS = {"psnr_db": psnr_db, "ssim": ssim}
