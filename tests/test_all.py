"""Unit tests against known values. Synthetic data only; no dataset needed.

    python -m unittest discover -s tests
"""
import copy
import math
import tempfile
import tomllib
import unittest
from pathlib import Path

import numpy as np
import torch

from xrayenh.baselines import gaussian_filter, median_filter, tune
from xrayenh.degrade import degrade, fixed_degradation, sample_training_photons
from xrayenh.evaluate import bootstrap_ci, check_run_configs
from xrayenh.metrics import SSIM_C1, psnr_db, ssim
from xrayenh.models import ARCHITECTURES, build_model

CFG = tomllib.loads((Path(__file__).resolve().parent.parent / "config.toml").read_text())


def dcfg(**overrides):
    return {**CFG["degrade"], **overrides}


class TestMetrics(unittest.TestCase):
    def test_psnr_known_value(self):
        target = torch.full((2, 1, 16, 16), 0.5)
        self.assertTrue(torch.allclose(psnr_db(target + 0.1, target), torch.tensor([20.0, 20.0], dtype=torch.float64), atol=1e-5))

    def test_ssim_identical_is_one(self):
        x = torch.rand(2, 1, 32, 32, generator=torch.Generator().manual_seed(0))
        self.assertTrue(torch.allclose(ssim(x, x), torch.ones(2, dtype=torch.float64)))

    def test_ssim_constant_images_closed_form(self):
        a, b = 0.2, 0.6  # zero variance, so SSIM reduces to its luminance term
        got = ssim(torch.full((1, 1, 32, 32), a), torch.full((1, 1, 32, 32), b))
        self.assertAlmostEqual(float(got), (2 * a * b + SSIM_C1) / (a * a + b * b + SSIM_C1), places=5)

    def test_ssim_falls_with_noise(self):
        g = torch.Generator().manual_seed(0)
        x = torch.rand(1, 1, 64, 64, generator=g)
        s = [float(ssim((x + sd * torch.randn(x.shape, generator=g)).clamp(0, 1), x)) for sd in (0.02, 0.1, 0.3)]
        self.assertTrue(s[0] > s[1] > s[2])


class TestDegrade(unittest.TestCase):
    def test_high_dose_is_binning_only(self):
        g = torch.Generator().manual_seed(0)
        clean = torch.full((1, 1, 16, 16), 0.4)
        out = degrade(clean, torch.tensor([1e12]), dcfg(), g)
        self.assertTrue(torch.allclose(out, clean, atol=1e-4))

    def test_noise_level_matches_poisson_theory(self):
        # No binning. For a flat image p, SD of p_noisy ~ 1 / (a * sqrt(N0 * exp(-a p))).
        cfg, p, n0 = dcfg(downsample_factor=1), 0.5, 400.0
        out = degrade(torch.full((1, 1, 256, 256), p), torch.tensor([n0]), cfg, torch.Generator().manual_seed(0))
        expected_sd = 1 / (cfg["attenuation_range"] * math.sqrt(n0 * math.exp(-cfg["attenuation_range"] * p)))
        self.assertAlmostEqual(float(out.std()), expected_sd, delta=0.05 * expected_sd)
        self.assertAlmostEqual(float(out.mean()), p, delta=0.01)

    def test_dense_regions_are_noisier(self):
        g = torch.Generator().manual_seed(0)
        cfg = dcfg(downsample_factor=1)
        sd = [float(degrade(torch.full((1, 1, 128, 128), p), torch.tensor([300.0]), cfg, g).std()) for p in (0.2, 0.8)]
        self.assertGreater(sd[1], 2 * sd[0])

    def test_lower_dose_is_worse(self):
        clean = torch.rand(4, 1, 32, 32, generator=torch.Generator().manual_seed(1))
        psnr = [float(psnr_db(fixed_degradation(clean, n, dcfg(), 0), clean).mean()) for n in (30.0, 300.0, 3000.0)]
        self.assertTrue(psnr[0] < psnr[1] < psnr[2])

    def test_fixed_degradation_is_reproducible_and_bounded(self):
        clean = torch.rand(2, 1, 32, 32, generator=torch.Generator().manual_seed(2))
        a, b = fixed_degradation(clean, 100.0, dcfg(), 7), fixed_degradation(clean, 100.0, dcfg(), 7)
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a, fixed_degradation(clean, 100.0, dcfg(), 8)))
        self.assertTrue(a.min() >= 0 and a.max() <= 1 and a.shape == clean.shape)

    def test_rejects_bad_input(self):
        g = torch.Generator().manual_seed(0)
        with self.assertRaises(AssertionError):
            degrade(torch.full((1, 1, 15, 15), 0.5), torch.tensor([100.0]), dcfg(), g)  # not divisible by 2
        with self.assertRaises(AssertionError):
            degrade(torch.full((1, 1, 16, 16), 1.5), torch.tensor([100.0]), dcfg(), g)  # out of range

    def test_training_doses_in_range(self):
        n = sample_training_photons(2000, dcfg(), torch.Generator().manual_seed(0))
        self.assertTrue(n.min() >= CFG["degrade"]["train_photons_min"] and n.max() <= CFG["degrade"]["train_photons_max"])
        geometric_mid = math.sqrt(CFG["degrade"]["train_photons_min"] * CFG["degrade"]["train_photons_max"])
        self.assertAlmostEqual(float((n < geometric_mid).float().mean()), 0.5, delta=0.04)  # log-uniform


class TestModels(unittest.TestCase):
    def test_untrained_model_is_identity(self):
        x = torch.rand(2, 1, 32, 32, generator=torch.Generator().manual_seed(0))
        for arch in ARCHITECTURES:
            torch.manual_seed(0)
            self.assertTrue(torch.equal(build_model(arch, CFG["model"])(x), x), arch)

    def test_fully_convolutional(self):
        for arch in ARCHITECTURES:
            model = build_model(arch, CFG["model"])
            for size in ((64, 64), (224, 224), (128, 96)):
                self.assertEqual(model(torch.zeros(1, 1, *size)).shape, (1, 1, *size))

    def test_unet_rejects_indivisible_size(self):
        with self.assertRaises(AssertionError):
            build_model("unet", CFG["model"])(torch.zeros(1, 1, 30, 30))

    def test_one_training_step_reduces_loss(self):
        g = torch.Generator().manual_seed(0)
        clean = torch.rand(4, 1, 32, 32, generator=g) * 0.5 + 0.25
        noisy = fixed_degradation(clean, 100.0, dcfg(), 0)
        for arch in ARCHITECTURES:
            torch.manual_seed(0)
            model = build_model(arch, CFG["model"])
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            first = None
            for _ in range(30):
                loss = (model(noisy) - clean).abs().mean()
                first = first if first is not None else loss.item()
                opt.zero_grad(); loss.backward(); opt.step()
            self.assertLess(loss.item(), first, arch)


class TestBaselinesAndStats(unittest.TestCase):
    def test_filters_preserve_constant_image(self):
        x = torch.full((1, 1, 16, 16), 0.3)
        self.assertTrue(torch.allclose(gaussian_filter(x, 1.5), x, atol=1e-6))
        self.assertTrue(torch.allclose(median_filter(x, 3), x))

    def test_median_removes_single_outlier(self):
        x = torch.full((1, 1, 9, 9), 0.3)
        x[0, 0, 4, 4] = 1.0
        self.assertTrue(torch.allclose(median_filter(x, 3), torch.full_like(x, 0.3)))

    def test_tune_picks_no_smoothing_for_clean_input(self):
        clean = torch.rand(2, 1, 32, 32, generator=torch.Generator().manual_seed(0))
        best, _ = tune("gaussian", [0.01, 1.0, 3.0], clean, clean)
        self.assertEqual(best, 0.01)

    def test_bootstrap_ci_covers_mean_and_is_reproducible(self):
        v = np.random.default_rng(0).normal(2.0, 1.0, 500)
        lo, hi = bootstrap_ci(v, 1000, 0, 0.95)
        self.assertTrue(lo < v.mean() < hi)
        self.assertAlmostEqual(hi - lo, 2 * 1.96 * v.std(ddof=1) / math.sqrt(500), delta=0.03)
        self.assertEqual([lo, hi], bootstrap_ci(v, 1000, 0, 0.95))


def _write_toml(path, cfg):
    """Minimal TOML writer for the value types config.toml uses."""
    def val(v):
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, str):
            return '"' + v + '"'
        if isinstance(v, list):
            return "[" + ", ".join(val(x) for x in v) + "]"
        if isinstance(v, dict):
            return "{ " + ", ".join(f"{k} = {val(x)}" for k, x in v.items()) + " }"
        return repr(v)

    lines = []
    def table(name, d):
        scalars = {k: v for k, v in d.items() if not (isinstance(v, dict) and k in SUBTABLES.get(name, ()))}
        lines.append(f"[{name}]")
        lines.extend(f"{k} = {val(v)}" for k, v in scalars.items())
        for k in SUBTABLES.get(name, ()):
            table(f"{name}.{k}", d[k])
    SUBTABLES = {"model": tuple(cfg["model"])}
    for name, d in cfg.items():
        table(name, d)
    path.write_text("\n".join(lines) + "\n")


class TestRunConfigCheck(unittest.TestCase):
    """evaluate.py must refuse runs trained under a different config."""

    def _runs(self, td, *cfgs):
        dirs = []
        for i, c in enumerate(cfgs):
            d = Path(td) / f"run{i}"
            d.mkdir()
            _write_toml(d / "config.toml", c)
            dirs.append(d)
        return dirs

    def test_writer_round_trips_config(self):
        with tempfile.TemporaryDirectory() as td:
            _write_toml(Path(td) / "c.toml", CFG)
            self.assertEqual(tomllib.loads((Path(td) / "c.toml").read_text()), CFG)

    def test_identical_configs_pass(self):
        with tempfile.TemporaryDirectory() as td:
            check_run_configs(CFG, self._runs(td, CFG, CFG))

    def test_eval_section_may_differ(self):
        run = copy.deepcopy(CFG)
        run["eval"]["batch_size"] = 1
        with tempfile.TemporaryDirectory() as td:
            check_run_configs(CFG, self._runs(td, run))

    def test_each_defining_section_is_checked(self):
        changes = {
            "data": ("image_size", 128),
            "degrade": ("nominal_photons", 100.0),
            "train": ("epochs", 1),
        }
        for section, (key, value) in changes.items():
            run = copy.deepcopy(CFG)
            run[section][key] = value
            with self.subTest(section=section), tempfile.TemporaryDirectory() as td:
                with self.assertRaisesRegex(ValueError, rf"run1: \[{section}\] differs"):
                    check_run_configs(CFG, self._runs(td, CFG, run))

    def test_nested_model_setting_is_checked(self):
        run = copy.deepcopy(CFG)
        run["model"]["unet"]["base_width"] = 16
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError, r"run0: \[model\] differs"):
                check_run_configs(CFG, self._runs(td, run))

    def test_missing_section_is_refused(self):
        run = copy.deepcopy(CFG)
        del run["degrade"]
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError, r"\[degrade\]"):
                check_run_configs(CFG, self._runs(td, run))


if __name__ == "__main__":
    unittest.main()
