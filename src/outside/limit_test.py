"""Can larger images or a chest X-ray start pass the 0.79 limit? Rules: docs/outside_repair/PLAN_4_LIMIT.md.

Trains 30 models on the pool, in the same parts as the baby test, whose 15 models are the control.
Finished models are skipped, so training can be stopped and restarted. Saves totals only.

Usage:
    python src/outside/limit_test.py
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.dataset import ChestXrayDataset
from src.models.vision_encoder import ChestXrayVisionModel
from src.outside import local_age_test
from src.outside.common import EXTERNAL, MODELS, RESULTS, device, load_model, score
from src.outside.local_age_test import FOLDS, RUNS, age_groups, divide, look_alikes
from src.outside.reader_test import bootstrap, facts, same_group_auroc, strata
from src.outside.repair import batches, step_count
from src.seeding import set_seed

CHANGES = {"chest_start": 224, "large_images": 448}  # image size in pixels
CHEST_WEIGHTS = "densenet121-res224-all"
# The library's own copy on Hugging Face, which publishes this checksum
CHEST_URL = "https://huggingface.co/torchxrayvision/densenet121-res224-all/resolve/main/model.pt"
CHEST_SHA256 = "56524913dd16a906422e8d8b66a7a5c46be1d82eb7ac012d8103776f1aa68899"
SMALL_EFFECT = 0.02


# --- models -------------------------------------------------------------------------------------


def chest_features() -> dict:
    """Feature weights of the public chest X-ray model (28 MB, downloaded on first use)."""
    import torchxrayvision as xrv

    name = xrv.models.model_urls[CHEST_WEIGHTS]["weights_url"].rsplit("/", 1)[1]
    path = Path(xrv.utils.get_cache_dir()) / name  # where the library looks for it
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(CHEST_URL, str(path), hash_prefix=CHEST_SHA256)
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHEST_SHA256:
        raise SystemExit(f"{path} is not the published chest X-ray model. Nothing was trained.")
    return xrv.models.DenseNet(weights=CHEST_WEIGHTS).features.state_dict()


def adapt_first_layer(weights: dict) -> dict:
    """Make weights for one grey channel in [-1024, 1024] fit this project's input.

    Here a grey level g in [0, 1] enters as (g - 0.5) / 0.25 in three equal channels, which is the
    library's input divided by 512. The first normalisation is rescaled, so its output is the same.
    """
    out = dict(weights)
    out["conv0.weight"] = weights["conv0.weight"].repeat(1, 3, 1, 1) / 3
    out["norm0.running_mean"] = weights["norm0.running_mean"] / 512
    out["norm0.running_var"] = weights["norm0.running_var"] / 512**2
    return out


def new_model(change: str, chest: dict) -> ChestXrayVisionModel:
    model = ChestXrayVisionModel(num_classes=1, pretrained=change != "chest_start", use_cbam=True)
    if change == "chest_start":
        model.features.load_state_dict(chest)
    if change == "large_images":
        for module in model.features.modules():
            if hasattr(module, "memory_efficient"):
                module.memory_efficient = True  # recomputes instead of storing; same result, less memory
    return model


def fit(model: nn.Module, images: np.ndarray, labels: np.ndarray, seed: int, mixed: bool, steps=None):
    """The fixed recipe of repair.train, with optional mixed precision."""
    target = device()
    mixed = mixed and target.type == "cuda"
    model.to(target).train()
    steps = steps or step_count(len(images))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    scaler = torch.amp.GradScaler(target.type, enabled=mixed)
    augment = ChestXrayDataset._build_transform(images.shape[1], train=True)
    loss_function = nn.BCEWithLogitsLoss()
    for step, index in enumerate(batches(len(images), steps, np.random.default_rng(seed)), start=1):
        x = torch.stack([augment(Image.fromarray(images[i]).convert("RGB")) for i in index]).to(target)
        y = torch.from_numpy(labels[index].astype(np.float32)).to(target)
        optimizer.zero_grad()
        with torch.autocast(target.type, enabled=mixed):
            output = model(x).reshape(-1)
        loss = loss_function(output.float(), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        if step % 100 == 0 or step == steps:
            if not np.isfinite(loss.item()):
                raise SystemExit("The training loss is not a number. This model was not saved.")
            print(f"    step {step}/{steps}, training loss {loss.item():.3f}", flush=True)
    return model


def checkpoint(change: str, run: int, fold: int) -> Path:
    return MODELS.with_name("limit_test") / f"{change}_run{run}_part{fold}.pth"


def train_missing(images: dict, labels: np.ndarray, parts: np.ndarray, chest: dict) -> None:
    jobs = [(change, run, fold) for change in CHANGES for run in range(RUNS) for fold in range(FOLDS)]
    for number, (change, run, fold) in enumerate(jobs, start=1):
        path = checkpoint(change, run, fold)
        print(f"[{number}/{len(jobs)}] {change}, run {run}, part {fold} kept out", flush=True)
        if path.exists():
            print("    done, skipped", flush=True)
            continue
        began, seed, learn = time.time(), 100 * (run + 1) + fold, parts[run] != fold
        set_seed(seed)
        model = new_model(change, chest)
        fit(model, images[CHANGES[change]][learn], labels[learn], seed, mixed=change == "large_images")
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".tmp")
        torch.save({"model_state_dict": model.state_dict(), "use_cbam": True}, partial)
        partial.replace(path)
        print(f"    finished in {(time.time() - began) / 60:.1f} minutes", flush=True)


# --- images and scores --------------------------------------------------------------------------


def load_images(names, size: int) -> np.ndarray:
    """Unchanged grey images, resized as in the first study."""
    out = np.empty((len(names), size, size), dtype=np.uint8)
    for i, name in enumerate(names):
        with Image.open(EXTERNAL / "images" / name) as image:
            out[i] = np.asarray(image.convert("L").resize((size, size), Image.Resampling.BILINEAR))
        if (i + 1) % 1000 == 0 or i + 1 == len(names):
            print(f"  images at {size} pixels: {i + 1}/{len(names)}", flush=True)
    return out


def unseen_scores(path_of, images: np.ndarray, parts: np.ndarray) -> np.ndarray:
    """[runs, images]; each image is scored by the model that never saw it."""
    out = np.empty(parts.shape)
    for run in range(RUNS):
        for fold in range(FOLDS):
            unseen = parts[run] == fold
            out[run, unseen] = score(load_model(path_of(run, fold)), images[unseen])
    return out


# --- comparisons --------------------------------------------------------------------------------


def verdict(result: dict) -> str:
    """The table of the plan."""
    better = result["ci_low"] > 0 and result["min_model"] > 0
    small = result["ci_high"] < SMALL_EFFECT
    if better:
        return "better, but small" if small else "better"
    return "no useful gain" if small else "unclear"


def analyse(labels, readers, ages, dense, parts, scores: dict):
    """Every number of the plan; `scores` holds [runs, images] for the control and each change."""
    everyone, baby = np.ones(len(labels), dtype=bool), ages == "baby"
    faint = ~labels | ~dense
    same_reader = np.stack([strata(p, readers) for p in parts])
    layers, index = strata(ages, labels), np.arange(len(labels))

    def auroc(chosen, name, run, keep, groups=parts):
        chosen = chosen[keep[chosen]]
        return same_group_auroc(labels[chosen], scores[name][run][chosen], groups[run][chosen])

    rows, answers = [], {}
    for change in CHANGES:
        for title, keep, level in (
            ("main: all images", everyone, 97.5),
            ("extra: under 1 year", baby, 99),
            ("extra: fainter pneumonia", faint, 99),
        ):

            def gain(i, change=change, keep=keep):
                return [auroc(i, change, r, keep) - auroc(i, "control", r, keep) for r in range(len(parts))]

            rows.append({"change": change, "comparison": title, **bootstrap(gain, layers, level)})
            if title.startswith("main"):
                answers[change] = verdict(rows[-1])

    views = {
        "all": (everyone, parts), "under 1 year": (baby, parts), "1 to 5 years": (ages == "child", parts),
        "fainter pneumonia": (faint, parts), "dense pneumonia": (~labels | dense, parts),
        "all, same-radiologist pairs": (everyone, same_reader),
    }  # fmt: skip
    totals = [
        {
            "group": group, "models": name,
            "pneumonia": int(labels[keep].sum()), "no_finding": int((~labels[keep]).sum()),
            "auroc_mean": float(np.mean(values)), "auroc_std": float(np.std(values, ddof=1)),
        }
        for group, (keep, groups) in views.items() for name in scores
        for values in [[auroc(index, name, run, keep, groups) for run in range(len(parts))]]
    ]  # fmt: skip
    return pd.DataFrame(rows), pd.DataFrame(totals), answers


def main():
    out = RESULTS / "limit"
    if (out / "comparisons.csv").exists():
        raise SystemExit("The limit test has already been run. Its results are computed only once.")
    if not all(local_age_test.checkpoint(r, f).exists() for r in range(RUNS) for f in range(FOLDS)):
        raise SystemExit("The 15 control models of the baby test are missing. Nothing was trained.")
    print("Getting the chest X-ray start", flush=True)
    chest = adapt_first_layer(chest_features())
    new_model("chest_start", chest)  # stops here, not after an hour, if the weights do not fit
    print("Reading radiologists and ages, and looking for look-alike images", flush=True)
    pool, _other = facts()
    labels, readers = pool["primary"].to_numpy() > 0.5, pool["reader"].to_numpy()
    ages, names = age_groups(pool["age"].to_numpy()), pool["Image Index"]
    pairs, keys = look_alikes(names), strata(ages, labels, readers)
    parts = np.stack([divide(keys, pairs, run) for run in range(RUNS)])
    images = {size: load_images(names, size) for size in CHANGES.values()}

    train_missing(images, labels, parts, chest)

    print("Scoring every image with models that never saw it", flush=True)
    scores = {"control": unseen_scores(local_age_test.checkpoint, images[224], parts)}
    for change, size in CHANGES.items():
        scores[change] = unseen_scores(lambda r, f, c=change: checkpoint(c, r, f), images[size], parts)
    print("Computing the intervals (a few minutes)", flush=True)
    compared, totals, answers = analyse(labels, readers, ages, pool["dense"].to_numpy(), parts, scores)

    out.mkdir(parents=True, exist_ok=True)
    totals.round(4).to_csv(out / "groups.csv", index=False)
    (out / "verdict.json").write_text(json.dumps(answers, indent=2), encoding="utf-8")
    compared.round(4).to_csv(out / "comparisons.csv", index=False)
    print(totals.round(3).to_string(index=False), compared.round(3).to_string(index=False), sep="\n\n")
    for change, answer in answers.items():
        print(f"\nVERDICT BY THE WRITTEN RULE, {change}: {answer}")


if __name__ == "__main__":
    main()
