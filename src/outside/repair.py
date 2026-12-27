"""Part 2 of docs/outside_repair/PLAN.md: retrain with 100, 500 or all local labels.

Uses the pool only and prints no test score. Finished runs are skipped, so it can be stopped and restarted.

Usage:
    python src/outside/repair.py
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.dataset import ChestXrayDataset
from src.models.vision_encoder import ChestXrayVisionModel
from src.outside.common import (
    BUDGETS,
    SEEDS,
    SIZE,
    STARTS,
    baseline_checkpoint,
    changed_images,
    device,
    load_model,
    outside_table,
    repaired_checkpoint,
)
from src.seeding import set_seed

BATCH, MIN_STEPS, PASSES = 32, 300, 10


def draw(labels: np.ndarray, budget: str, run: int) -> np.ndarray:
    """Pool positions for one run: a random draw with the natural share of pneumonia."""
    if budget == "all":
        return np.arange(len(labels))
    rng = np.random.default_rng(1000 + run)
    positives, negatives = np.flatnonzero(labels), np.flatnonzero(~labels)
    wanted = round(int(budget) * labels.mean())
    return np.concatenate(
        [rng.choice(positives, wanted, False), rng.choice(negatives, int(budget) - wanted, False)]
    )


def step_count(images: int) -> int:
    return max(MIN_STEPS, PASSES * -(-images // BATCH))


def batches(count: int, steps: int, rng: np.random.Generator):
    """`steps` batches of positions; every image is used once before any is used again."""
    waiting = np.empty(0, dtype=int)
    for _ in range(steps):
        while len(waiting) < BATCH:
            waiting = np.concatenate([waiting, rng.permutation(count)])
        yield waiting[:BATCH]
        waiting = waiting[BATCH:]


def train(start: str, images: np.ndarray, labels: np.ndarray, run: int) -> nn.Module:
    set_seed(run)
    if start == "guangzhou":
        model = load_model(baseline_checkpoint(SEEDS[run % len(SEEDS)]))
    else:
        model = ChestXrayVisionModel(num_classes=1, pretrained=True, use_cbam=True)
    target = device()
    model.to(target).train()
    steps = step_count(len(images))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    augment = ChestXrayDataset._build_transform(SIZE, train=True)
    loss_function = nn.BCEWithLogitsLoss()
    for step, index in enumerate(batches(len(images), steps, np.random.default_rng(run)), start=1):
        x = torch.stack([augment(Image.fromarray(images[i]).convert("RGB")) for i in index]).to(target)
        y = torch.from_numpy(labels[index].astype(np.float32)).to(target)
        optimizer.zero_grad()
        loss = loss_function(model(x).reshape(-1), y)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 100 == 0 or step == steps:
            print(f"    step {step}/{steps}, training loss {loss.item():.3f}", flush=True)
    return model


def main():
    labels = outside_table("pool")["primary"].to_numpy() > 0.5
    images = changed_images("pool", ["original"])["original"]
    jobs = [(b, run, start) for b, runs in BUDGETS.items() for run in range(runs) for start in STARTS]
    for number, (budget, run, start) in enumerate(jobs, start=1):
        path = repaired_checkpoint(start, budget, run)
        print(f"[{number}/{len(jobs)}] {start} start, {budget} images, run {run}", flush=True)
        if path.exists():
            print("    done, skipped", flush=True)
            continue
        began = time.time()
        chosen = draw(labels, budget, run)
        model = train(start, images[chosen], labels[chosen], run)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".tmp")
        torch.save({"model_state_dict": model.state_dict(), "use_cbam": True}, partial)
        partial.replace(path)
        print(f"    finished in {(time.time() - began) / 60:.1f} minutes", flush=True)


if __name__ == "__main__":
    main()
