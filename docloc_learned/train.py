"""Train M3 or M4 on the SmartDoc caches.

    python -m docloc_learned.train --model m3 --seed 0 --out ~/CS423/weights/m3_s0

The epoch with the best validation JI (document frame, SmartDoc definition)
is kept as best.pt. metrics.json and log.csv in the output folder describe
the run.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from docloc_core.metrics import ji_docframe

from . import registry
from .common import ENCODER, INPUT_SIZE
from .dataset import SmartDocCache, build_cache


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, choices=sorted(registry.MODELS))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--every-nth", type=int, default=5, help="frame step of the SmartDoc caches")
    p.add_argument("--data-root", default=None, help="data root (default: $DOCLOC_DATA)")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    # For quick checks of the pipeline.
    p.add_argument("--limit-train", type=int, default=None, help="random subset of training frames")
    p.add_argument("--limit-val", type=int, default=None, help="random subset of validation frames")
    p.add_argument("--max-iters", type=int, default=None, help="cap on iterations per epoch")
    return p.parse_args(argv)


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds the CUDA and MPS generators
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    # torch gives each worker a seed derived from the loader generator;
    # pass it on to numpy and random, which the augmentations use.
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def subset(indices: np.ndarray, limit: int | None, seed: int) -> np.ndarray:
    if limit is None or limit >= len(indices):
        return indices
    return np.sort(np.random.default_rng(seed).choice(indices, limit, replace=False))


def to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, module, loader, device) -> dict:
    model.eval()
    losses, jis = [], []
    for batch in loader:
        batch = to_device(batch, device)
        outputs = model(batch["image"])
        losses.append(module.loss(outputs, batch).item() * len(batch["image"]))

        # The document-frame JI does not change when prediction and ground
        # truth are scaled by the same factors, so it can be computed directly
        # in the resized frame.
        size = batch["image"].shape[-1]
        preds = module.decode(outputs, (size, size))
        gts = batch["corners"].cpu().numpy() * size
        doc_sizes = batch["doc_size"].cpu().numpy()
        for pred, gt, doc_size in zip(preds, gts, doc_sizes):
            jis.append(ji_docframe(pred, gt, doc_size))

    jis = np.array(jis)
    return {
        "loss": float(np.sum(losses) / len(jis)),
        "ji": float(jis.mean()),
        "frac_ji_ge_0.9": float((jis >= 0.9).mean()),
    }


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = pick_device(args.device)
    module = registry.get_module(args.model)

    for split in ("train", "val"):
        build_cache(split, args.every_nth, INPUT_SIZE, args.data_root)
    train_ds = SmartDocCache("train", args.every_nth, root=args.data_root, augment=not args.no_augment)
    val_ds = SmartDocCache("val", args.every_nth, root=args.data_root)
    train_ds.indices = subset(train_ds.indices, args.limit_train, args.seed)
    val_ds.indices = subset(val_ds.indices, args.limit_val, args.seed)

    generator = torch.Generator().manual_seed(args.seed)
    loader_kw = dict(num_workers=args.workers, persistent_workers=args.workers > 0,
                     worker_init_fn=seed_worker)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                              generator=generator, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **loader_kw)

    model = module.build(ENCODER, pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(train_loader)
    if args.max_iters:
        steps_per_epoch = min(steps_per_epoch, args.max_iters)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * steps_per_epoch, eta_min=args.lr * 0.01)

    print(f"{args.model}: {len(train_ds)} train / {len(val_ds)} val frames, "
          f"{steps_per_epoch} steps per epoch, device {device}", flush=True)

    # Plain float32 on every device; no autocast.
    log_path = args.out / "log.csv"
    fields = ["epoch", "lr", "train_loss", "val_loss", "val_ji", "val_frac_ji_ge_0.9", "epoch_s"]
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(fields)

    best = {"val_ji": -math.inf}
    history = []
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        total, count = 0.0, 0
        for i, batch in enumerate(train_loader):
            if i >= steps_per_epoch:
                break
            batch = to_device(batch, device)
            loss = module.loss(model(batch["image"]), batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(batch["image"])
            count += len(batch["image"])

        val = evaluate(model, module, val_loader, device)
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": total / max(count, 1),
            "val_loss": val["loss"],
            "val_ji": val["ji"],
            "val_frac_ji_ge_0.9": val["frac_ji_ge_0.9"],
            "epoch_s": time.time() - t0,
        }
        history.append(row)
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([row[k] for k in fields])
        print(f"epoch {epoch:3d}  train {row['train_loss']:.4f}  val {row['val_loss']:.4f}  "
              f"JI {row['val_ji']:.4f}  JI>=0.9 {row['val_frac_ji_ge_0.9']:.3f}  "
              f"{row['epoch_s']:.0f}s", flush=True)

        if val["ji"] > best["val_ji"]:
            best = {"epoch": epoch, "val_ji": val["ji"], "val_frac_ji_ge_0.9": val["frac_ji_ge_0.9"]}
            torch.save({
                "model": model.state_dict(),
                "model_name": args.model,
                "encoder": ENCODER,
                "input_size": INPUT_SIZE,
                "epoch": epoch,
                "val_ji": val["ji"],
                "seed": args.seed,
            }, args.out / "best.pt")

        metrics = {
            "model": args.model,
            "seed": args.seed,
            "best_epoch": best["epoch"],
            "best_val_ji": best["val_ji"],
            "best_val_frac_ji_ge_0.9": best["val_frac_ji_ge_0.9"],
            "epochs_run": epoch,
            "wall_time_s": time.time() - start,
            "device": str(device),
            "torch": torch.__version__,
            "machine": platform.machine(),
            "n_train": len(train_ds),
            "n_val": len(val_ds),
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "history": history,
        }
        with open(args.out / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

    print(f"best epoch {best['epoch']}: val JI {best['val_ji']:.4f}, "
          f"total {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
