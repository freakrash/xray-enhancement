"""Train one restoration model.

    python -m xrayenh.train --config config.toml --architecture unet --seed 0 --out runs/unet_s0

--architecture and --seed are the experimental variables, so they are required
arguments. Everything else comes from the config file. Both architectures share
this one loop, the same data, the same degradation and the same loss, so the
architecture is the only thing that differs between conditions.

The TEST split is never loaded here: model selection uses validation only.
"""
import argparse
import json
import platform
import shutil
import time
import tomllib
from pathlib import Path

import numpy as np
import torch

from .data import load_splits, to_float
from .degrade import degrade, fixed_degradation, sample_training_photons
from .metrics import psnr_db
from .models import ARCHITECTURES, build_model, count_parameters


def load_config(path: Path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def get_device(name: str) -> torch.device:
    if name == "mps":
        assert torch.backends.mps.is_available(), "config asks for mps but it is not available"
    elif name == "cuda":
        assert torch.cuda.is_available(), "config asks for cuda but it is not available"
    elif name != "cpu":
        raise ValueError(f"unknown device {name!r}")
    return torch.device(name)


def loss_fn(name: str):
    if name == "l1":
        return lambda pred, target: (pred - target).abs().mean()
    raise ValueError(f"unknown loss {name!r}")


@torch.no_grad()
def restore(model, degraded: torch.Tensor, device, batch_size: int) -> torch.Tensor:
    """Run the model over full-size images, in order. Returns CPU float32 in [0,1]."""
    model.eval()
    out = [model(degraded[i : i + batch_size].to(device)).float().cpu() for i in range(0, len(degraded), batch_size)]
    return torch.cat(out).clamp(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--architecture", choices=ARCHITECTURES, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    tcfg, dcfg = cfg["train"], cfg["degrade"]
    device = get_device(tcfg["device"])
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)  # shuffling, doses, noise, crops

    args.out.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier run
    shutil.copy(args.config, args.out / "config.toml")

    splits = load_splits(cfg["data"], splits=("train", "val"))
    train_u8 = splits["train"]
    val_clean = to_float(splits["val"])
    val_degraded = fixed_degradation(val_clean, dcfg["nominal_photons"], dcfg, tcfg["val_degrade_seed"])
    val_input_psnr = float(psnr_db(val_degraded, val_clean).mean())

    model = build_model(args.architecture, cfg["model"]).to(device)
    criterion = loss_fn(tcfg["loss"])
    size, crop = cfg["data"]["image_size"], tcfg["crop_size"]
    assert crop <= size
    steps_per_epoch = int(np.ceil(len(train_u8) / tcfg["batch_size"]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["learning_rate"], weight_decay=tcfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tcfg["epochs"] * steps_per_epoch)
    print(f"{args.architecture}: {count_parameters(model):,} parameters; validation input PSNR {val_input_psnr:.2f} dB", flush=True)

    best, history, t0 = -float("inf"), [], time.time()
    for epoch in range(tcfg["epochs"]):
        model.train()
        order = torch.randperm(len(train_u8), generator=rng)
        losses = []
        for i in range(0, len(order), tcfg["batch_size"]):
            clean = to_float(train_u8[order[i : i + tcfg["batch_size"]]])
            photons = sample_training_photons(len(clean), dcfg, rng)
            degraded = degrade(clean, photons, dcfg, rng)  # whole image first, so the crop has no border artefacts
            top = int(torch.randint(0, size - crop + 1, (1,), generator=rng))
            left = int(torch.randint(0, size - crop + 1, (1,), generator=rng))
            x = degraded[:, :, top : top + crop, left : left + crop].to(device)
            y = clean[:, :, top : top + crop, left : left + crop].to(device)
            loss = criterion(model(x), y)
            assert torch.isfinite(loss), f"loss became {loss.item()} at epoch {epoch}"
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())

        val_psnr = float(psnr_db(restore(model, val_degraded, device, cfg["eval"]["batch_size"]), val_clean).mean())
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_psnr_db": val_psnr})
        if val_psnr > best:
            best = val_psnr
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "architecture": args.architecture}, args.out / "best.pt")
        print(f"epoch {epoch:2d}  loss {history[-1]['train_loss']:.5f}  val PSNR {val_psnr:.2f} dB  "
              f"({time.time() - t0:.0f}s)", flush=True)

    (args.out / "history.json").write_text(json.dumps(history, indent=2))
    (args.out / "run_info.json").write_text(json.dumps({
        "architecture": args.architecture, "seed": args.seed, "device": str(device),
        "parameters": count_parameters(model), "best_val_psnr_db": best, "val_input_psnr_db": val_input_psnr,
        "train_seconds": time.time() - t0, "torch": torch.__version__, "numpy": np.__version__,
        "python": platform.python_version(), "platform": platform.platform(),
    }, indent=2))


if __name__ == "__main__":
    main()
