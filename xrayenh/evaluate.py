"""Evaluate every finished run on the TEST split. Run this once, at the end.

    python -m xrayenh.evaluate --config config.toml --runs-root runs --out results

The [eval] section is read from --config. Everything that defines the trained
models (data, degradation, model, train) must be identical in --config and in
the config saved with each run, or the script stops.

For each dose in [eval].photon_levels it scores: the degraded input, the two
classical filters (tuned on validation at that dose) and every trained model.
Writes results/results.json, results/examples.png and results/robustness.png.
"""
import argparse
import json
import tomllib
from pathlib import Path

import numpy as np
import torch

from .baselines import FILTERS, tune
from .data import load_splits, to_float
from .degrade import fixed_degradation
from .metrics import METRICS
from .models import build_model
from .train import get_device, restore


def score(pred, clean) -> dict:
    """Per-image values of every metric, as numpy arrays."""
    return {name: fn(pred, clean).numpy() for name, fn in METRICS.items()}


def bootstrap_ci(values: np.ndarray, n_boot: int, seed: int, level: float) -> list:
    """Percentile interval for the mean of per-image values (images resampled)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    alpha = (1 - level) / 2
    return [float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))]


DEFINING_SECTIONS = ("data", "degrade", "model", "train")


def check_run_configs(cfg: dict, run_dirs, config_name="--config") -> None:
    """Stop if any run was trained under different data, degradation, model or
    training settings than `cfg`. The [eval] section may differ.

    Raises ValueError rather than using assert, so the check still runs under
    `python -O`."""
    for d in run_dirs:
        run_cfg = tomllib.loads((Path(d) / "config.toml").read_text())
        for section in DEFINING_SECTIONS:
            if run_cfg.get(section) != cfg.get(section):
                raise ValueError(f"{Path(d).name}: [{section}] differs from {config_name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--runs-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    run_dirs = sorted(p for p in args.runs_root.iterdir() if (p / "run_info.json").exists())
    assert run_dirs, f"no finished runs in {args.runs_root}"
    cfg = tomllib.loads(args.config.read_text())
    check_run_configs(cfg, run_dirs, args.config)
    ecfg, dcfg = cfg["eval"], cfg["degrade"]
    device = get_device(cfg["train"]["device"])
    nominal = dcfg["nominal_photons"]
    assert nominal in ecfg["photon_levels"]

    splits = load_splits(cfg["data"], splits=("val", "test"))
    val_clean, test_clean = to_float(splits["val"]), to_float(splits["test"])

    models = {}
    for d in run_dirs:
        info = json.loads((d / "run_info.json").read_text())
        ckpt = torch.load(d / "best.pt", map_location="cpu", weights_only=True)
        assert ckpt["architecture"] == info["architecture"]
        model = build_model(info["architecture"], cfg["model"])
        model.load_state_dict(ckpt["state_dict"])
        models[d.name] = (info, model.to(device))
    architectures = sorted({info["architecture"] for info, _ in models.values()})

    per_image = {}  # level -> method -> metric -> per-image array
    tuned, pictures = {}, {}
    for li, level in enumerate(ecfg["photon_levels"]):
        # a different noise draw for each dose and for val vs test
        val_deg = fixed_degradation(val_clean, level, dcfg, cfg["train"]["val_degrade_seed"] + 10 * (li + 1))
        test_deg = fixed_degradation(test_clean, level, dcfg, ecfg["test_degrade_seed"] + li)
        methods = {"input": test_deg}
        tuned[level] = {}
        for fname, candidates in (("gaussian", ecfg["gaussian_sigmas"]), ("median", ecfg["median_sizes"])):
            param, val_psnr = tune(fname, candidates, val_deg, val_clean)
            tuned[level][fname] = {"parameter": param, "val_psnr_db": val_psnr}
            methods[fname] = FILTERS[fname](test_deg, param)
        for name, (_, model) in models.items():
            methods[name] = restore(model, test_deg, device, ecfg["batch_size"])
        per_image[level] = {m: score(pred, test_clean) for m, pred in methods.items()}
        if level == nominal:
            pictures = {m: pred[ecfg["example_indices"]].clone() for m, pred in methods.items()}
        print(f"scored dose {level:g}", flush=True)

    def summarise(level, method):
        return {k: float(v.mean()) for k, v in per_image[level][method].items()}

    results = {"n_test": int(len(test_clean)), "nominal_photons": nominal, "tuned_filters": {str(k): v for k, v in tuned.items()},
               "runs": {name: {"architecture": info["architecture"], "seed": info["seed"], "parameters": info["parameters"],
                               "train_seconds": info["train_seconds"]} for name, (info, _) in models.items()},
               "by_dose": {}}
    for level in ecfg["photon_levels"]:
        entry = {m: summarise(level, m) for m in ("input", "gaussian", "median")}
        for arch in architectures:
            runs = [n for n, (info, _) in models.items() if info["architecture"] == arch]
            per_seed = [summarise(level, n) for n in runs]
            entry[arch] = {"n_seeds": len(runs), "per_seed": dict(zip(runs, per_seed))}
            for k in METRICS:
                vals = np.array([s[k] for s in per_seed])
                entry[arch][k] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)) if len(vals) > 1 else None}
        results["by_dose"][str(level)] = entry

    # Paired gain over the best classical filter at the nominal dose, with a bootstrap interval over test images.
    nom = per_image[nominal]
    best_filter = max(("gaussian", "median"), key=lambda f: nom[f]["psnr_db"].mean())
    results["paired_gain_vs_best_filter"] = {"filter": best_filter, "note": "seed-0 run of each architecture; images resampled", "by_architecture": {}}
    for arch in architectures:
        seed0 = [n for n, (info, _) in models.items() if info["architecture"] == arch and info["seed"] == 0]
        assert len(seed0) == 1, f"need exactly one seed-0 run for {arch}"
        gains = {}
        for k in METRICS:
            diff = nom[seed0[0]][k] - nom[best_filter][k]
            gains[k] = {"mean": float(diff.mean()), "ci": bootstrap_ci(diff, ecfg["n_bootstrap"], ecfg["bootstrap_seed"], ecfg["ci_level"]),
                        "fraction_of_images_improved": float((diff > 0).mean())}
        results["paired_gain_vs_best_filter"]["by_architecture"][arch] = gains

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2))

    # ---------- figures ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seed0_names = {arch: [n for n, (info, _) in models.items() if info["architecture"] == arch and info["seed"] == 0][0] for arch in architectures}
    columns = [("Clean reference", test_clean[ecfg["example_indices"]]), (f"Simulated low dose", pictures["input"]),
               (f"{best_filter.capitalize()} filter", pictures[best_filter])] + [(arch.upper(), pictures[seed0_names[arch]]) for arch in architectures]
    methods_for_psnr = [None, "input", best_filter] + [seed0_names[a] for a in architectures]
    rows = len(ecfg["example_indices"])
    fig, axes = plt.subplots(rows, len(columns), figsize=(3 * len(columns), 3 * rows), squeeze=False)
    for r, idx in enumerate(ecfg["example_indices"]):
        for c, (title, imgs) in enumerate(columns):
            ax = axes[r][c]
            ax.imshow(imgs[r, 0].numpy(), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            label = title if methods_for_psnr[c] is None else f"{title}\n{nom[methods_for_psnr[c]]['psnr_db'][idx]:.1f} dB"
            ax.set_title(label, fontsize=10)
    fig.suptitle(f"Test images {ecfg['example_indices']} at the nominal dose ({nominal:g} photons); indices fixed in advance", fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out / "examples.png", dpi=130)
    plt.close(fig)

    levels = ecfg["photon_levels"]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.axvspan(dcfg["train_photons_min"], dcfg["train_photons_max"], color="0.92", label="doses seen in training")
    for m, style in (("input", "k:"), ("gaussian", "C7--"), ("median", "C8--")):
        ax.plot(levels, [results["by_dose"][str(l)][m]["psnr_db"] for l in levels], style, marker="o", ms=4, label=m)
    for i, arch in enumerate(architectures):
        mean = np.array([results["by_dose"][str(l)][arch]["psnr_db"]["mean"] for l in levels])
        sd = np.array([results["by_dose"][str(l)][arch]["psnr_db"]["sd"] or 0.0 for l in levels])
        ax.errorbar(levels, mean, yerr=sd, marker="s", ms=4, capsize=3, color=f"C{i}", label=f"{arch} (mean ± SD over seeds)")
    ax.set_xscale("log"); ax.set_xlabel("dose (expected photons per pixel behind air)"); ax.set_ylabel("test PSNR (dB)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out / "robustness.png", dpi=130)
    plt.close(fig)
    print(json.dumps(results["by_dose"][str(nominal)], indent=2))
    print(json.dumps(results["paired_gain_vs_best_filter"], indent=2))


if __name__ == "__main__":
    main()
