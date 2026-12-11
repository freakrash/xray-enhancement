"""Simulated low-dose, low-resolution radiograph.

There is no public set of the same chest imaged at two doses, so the degraded
input is SIMULATED from the clean image. The steps, in acquisition order:

  1. Detector binning. s x s pixels are averaged (resolution loss).
  2. Photon noise. A radiograph is displayed so that dense tissue is bright,
     i.e. the display value p is proportional to attenuation. By Beer-Lambert
     the detector then receives on average
         N = photons * exp(-attenuation_range * p)
     quanta, and the number actually counted is Poisson(N). Dense (bright)
     regions get FEWER photons and are therefore NOISIER, as in a real
     under-exposed film.
  3. Back to display values: p_noisy = -ln(counts / photons) / attenuation_range.
  4. Bicubic interpolation back to the original pixel grid, clipped to [0, 1].

`photons` is the expected count per binned pixel behind air (p = 0); it is the
dose knob. This is a simplification: the source images are already processed
8-bit pictures, not raw detector data, and scatter, detector blur and
electronic noise are ignored.
"""
import torch
import torch.nn.functional as F


def degrade(clean: torch.Tensor, photons: torch.Tensor, degrade_cfg: dict, generator: torch.Generator) -> torch.Tensor:
    """clean: float32 (N,1,H,W) in [0,1] on CPU. photons: (N,) expected counts
    at p=0, one dose per image. Returns float32 (N,1,H,W) in [0,1]."""
    assert clean.ndim == 4 and clean.shape[1] == 1 and clean.device.type == "cpu"
    assert clean.min() >= 0 and clean.max() <= 1
    assert photons.shape == (clean.shape[0],) and (photons > 0).all()
    s, a = degrade_cfg["downsample_factor"], degrade_cfg["attenuation_range"]
    assert clean.shape[2] % s == 0 and clean.shape[3] % s == 0, "image size must be divisible by the binning factor"

    n0 = photons.to(clean.dtype).view(-1, 1, 1, 1)
    binned = F.avg_pool2d(clean, s) if s > 1 else clean
    expected_counts = n0 * torch.exp(-a * binned)
    counts = torch.poisson(expected_counts, generator=generator).clamp(min=degrade_cfg["min_counts"])
    noisy = -torch.log(counts / n0) / a
    if s > 1:
        noisy = F.interpolate(noisy, scale_factor=s, mode="bicubic", align_corners=False)
    return noisy.clamp(0.0, 1.0)


def sample_training_photons(n: int, degrade_cfg: dict, generator: torch.Generator) -> torch.Tensor:
    """Log-uniform doses, so each factor-of-two dose band is seen equally often."""
    lo = torch.log(torch.tensor(degrade_cfg["train_photons_min"]))
    hi = torch.log(torch.tensor(degrade_cfg["train_photons_max"]))
    assert hi > lo
    return torch.exp(lo + (hi - lo) * torch.rand(n, generator=generator))


def fixed_degradation(clean: torch.Tensor, photons: float, degrade_cfg: dict, seed: int) -> torch.Tensor:
    """The same degraded images every time for a given (images, dose, seed)."""
    g = torch.Generator().manual_seed(seed)
    return degrade(clean, torch.full((clean.shape[0],), float(photons)), degrade_cfg, g)
