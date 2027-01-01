"""Can a warning notice X-rays unlike the training images? Rules: docs/outside_repair/PLAN_8_WARNING.md.

Compares every image with the Guangzhou training images, through the model and through a simple check of
brightness, contrast and shape. Trains nothing. Results are computed once and saved as totals only.

Usage:
    python src/outside/warning_test.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.explain.external_eval_utils import auroc_fast
from src.outside.common import (
    EXTERNAL,
    RESULTS,
    SEEDS,
    SIZE,
    SOURCE,
    baseline_checkpoint,
    device,
    load_model,
    outside_table,
)
from src.outside.reader_test import same_group_auroc

GUANGZHOU_IMAGES = Path("data/raw/images")
OLD_SCORES = Path("docs/external_test/test/per_model.csv")
GUANGZHOU, VIETNAM = ("train", "val", "test"), ("holdout", "test")
EXPECTED = {"train": 3727, "val": 932, "test": 1165, "vietnam": 2289}
NEIGHBOUR, FALSE_ALARMS = 10, 0.05
SAMPLES, TOLERANCE, DEMO_SEED = 2000, 0.002, 42


# --- warning score ------------------------------------------------------------------------------


def read_images(paths) -> tuple[np.ndarray, np.ndarray]:
    """Grey images [n, size, size] as uint8, and width / height of each file."""
    pixels, shape = np.empty((len(paths), SIZE, SIZE), dtype=np.uint8), np.empty(len(paths))
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            shape[i] = image.width / image.height
            pixels[i] = np.asarray(image.convert("L").resize((SIZE, SIZE), Image.Resampling.BILINEAR))
        if (i + 1) % 500 == 0 or i + 1 == len(paths):
            print(f"  images: {i + 1}/{len(paths)}", flush=True)
    return pixels, shape


def simple_numbers(pixels: np.ndarray, shape: np.ndarray) -> np.ndarray:
    """Average brightness, contrast and shape of each image."""
    return np.stack([[p.mean() for p in pixels], [p.std() for p in pixels], shape], axis=1)


def read_model(model, pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Logits and fingerprints: average feature maps at four depths, each scaled to length 1, then joined."""
    target, parts = device(), {}
    model.to(target).eval()

    def keep(name):
        def hook(_module, _inputs, output):
            values = output.mean(dim=(2, 3)) if output.ndim == 4 else output
            parts[name] = torch.nn.functional.normalize(values.float(), dim=1).cpu().numpy()

        return hook

    layers = [getattr(model.features, f"transition{i}").relu for i in (1, 2, 3)]
    layers.append(next(m for m in model.classifier if isinstance(m, torch.nn.Flatten)))
    hooks = [layer.register_forward_hook(keep(i)) for i, layer in enumerate(layers)]
    logits, prints = [], []
    try:
        with torch.no_grad():
            for start in range(0, len(pixels), 64):
                batch = torch.from_numpy(pixels[start : start + 64]).to(target).float() / 255
                batch = ((batch - 0.5) / 0.25)[:, None].expand(-1, 3, -1, -1)
                logits.append(model(batch).reshape(-1).float().cpu().numpy())
                prints.append(np.concatenate([parts[i] for i in range(len(layers))], axis=1))
    finally:
        for hook in hooks:
            hook.remove()
    return np.concatenate(logits), np.concatenate(prints)


def distance(known: np.ndarray, new: np.ndarray, neighbour: int = NEIGHBOUR) -> np.ndarray:
    """Distance from each row of `new` to its `neighbour`-th closest row of `known`."""
    known, new = known.astype(np.float64), new.astype(np.float64)
    squares, out = (known**2).sum(1), []
    for start in range(0, len(new), 256):
        rows = new[start : start + 256]
        gaps = (rows**2).sum(1)[:, None] + squares - 2 * rows @ known.T
        out.append(np.partition(gaps, neighbour - 1, axis=1)[:, neighbour - 1])
    return np.sqrt(np.clip(np.concatenate(out), 0, None))


def warning_level(validation: np.ndarray, false_alarms: float = FALSE_ALARMS) -> float:
    """Smallest validation score with at most `false_alarms` of the scores above it."""
    ordered = np.sort(validation)
    return float(ordered[len(ordered) - 1 - int(np.floor(false_alarms * len(ordered) + 1e-9))])


def warning_scores(numbers: dict) -> dict:
    """Distances of all images but the training images; `numbers["train"]` holds the known examples."""
    return {name: distance(numbers["train"], rows) for name, rows in numbers.items() if name != "train"}


# --- verdicts -----------------------------------------------------------------------------------


def notices(vietnam: float, guangzhou: float) -> str:
    """Question 1, from the shares of images with a warning."""
    if vietnam < 0.50 or guangzhou > 0.10:
        return "failed"
    return "good" if vietnam >= 0.80 and guangzhou <= 0.08 else "unclear"


def beats(gain: dict) -> str:
    """Question 2, from the difference in warned Vietnam images."""
    if gain["ci_high"] < 0.10:
        return "failed"
    return "good" if gain["value"] >= 0.10 and gain["ci_low"] > 0 else "unclear"


def catches(result: dict) -> str:
    """Question 3, from the AUROC for wrong against right answers."""
    if result["ci_high"] < 0.60:
        return "failed"
    return "good" if result["value"] >= 0.60 and result["ci_low"] > 0.50 else "unclear"


def what_follows(answers: dict, same_label: dict) -> dict:
    """The section 'What follows' of the plan."""
    linked = answers["catches_wrong_answers"] == "good" and same_label["ci_low"] > 0.50
    if answers["notices_other_hospital"] != "good":
        demo = "no warning"
    elif answers["beats_simple_check"] != "good" and answers["simple_check_notices"] == "good":
        demo = "simple check"
    else:
        demo = "fingerprint"
    return {"demo_gets": demo, "demo_may_link_warning_to_wrong_answers": linked and demo == "fingerprint"}


# --- statistics ---------------------------------------------------------------------------------


def interval(value: float, draws) -> dict:
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"value": float(value), "ci_low": float(low), "ci_high": float(high)}


def redraw(strata: np.ndarray, rng) -> np.ndarray:
    """Row numbers of one bootstrap draw inside each stratum."""
    return np.concatenate([rng.choice(rows, len(rows)) for rows in map(np.flatnonzero, strata)])


def bootstrap(statistic, strata: np.ndarray, samples: int, seed: int = 0) -> dict:
    """`statistic(rows)` with a 95% interval; images are drawn inside each stratum."""
    rng, masks = np.random.default_rng(seed), [strata == s for s in np.unique(strata)]
    draws = [statistic(redraw(masks, rng)) for _ in range(samples)]
    return interval(statistic(np.arange(len(strata))), draws)


def extra_warnings(model: dict, simple: dict, strata: np.ndarray, samples: int, seed: int = 0) -> dict:
    """Share of warned Vietnam images, model minus simple check; levels are set again in each draw."""
    rng, masks = np.random.default_rng(seed), [strata == s for s in np.unique(strata)]

    def gain(validation, rows):
        shares = [(s["vietnam"][rows] > warning_level(s["val"][validation])).mean() for s in (model, simple)]
        return shares[0] - shares[1]

    count = len(model["val"])
    draws = [gain(rng.choice(count, count), redraw(masks, rng)) for _ in range(samples)]
    return interval(gain(np.arange(count), np.arange(len(strata))), draws)


def analyse(
    labels: dict, groups: np.ndarray, logits: dict, model: dict, simple: dict, samples: int = SAMPLES
):
    """Every number of the plan for one model. `labels` and `logits` have keys `test` and `vietnam`."""
    y, wrong = labels["vietnam"], (logits["vietnam"] >= 0) != labels["vietnam"]
    strata = np.array([f"{g}{int(label)}" for g, label in zip(groups, y)])
    shares, compared = [], []

    for check, scores in (("fingerprint", model), ("simple check", simple)):
        level = warning_level(scores["val"])
        home, away = scores["test"] > level, scores["vietnam"] > level
        home_wrong = (logits["test"] >= 0) != labels["test"]
        chosen = [
            ("guangzhou validation", "all", scores["val"] > level),
            ("guangzhou test", "all", home),
            ("guangzhou test", "pneumonia", home[labels["test"]]),
            ("guangzhou test", "no pneumonia", home[~labels["test"]]),
            ("guangzhou test", "right answers", home[~home_wrong]),
            ("guangzhou test", "wrong answers", home[home_wrong]),
            ("vietnam", "all", away),
            ("vietnam", "pneumonia", away[y]),
            ("vietnam", "no pneumonia", away[~y]),
            ("vietnam", "right answers", away[~wrong]),
            ("vietnam", "wrong answers", away[wrong]),
            ("vietnam", "missed pneumonia", away[wrong & y]),
            ("vietnam", "false pneumonia", away[wrong & ~y]),
            *(("vietnam", f"{g} images", away[groups == g]) for g in np.unique(groups)),
        ]
        shares += [
            {"check": check, "hospital": hospital, "images": which, "count": len(warned),
             "share_warned": float(warned.mean()) if len(warned) else np.nan}
            for hospital, which, warned in chosen
        ]  # fmt: skip

        values = scores["vietnam"]
        both, origin = np.concatenate([scores["test"], values]), np.repeat([0, 1], [len(home), len(away)])
        both_labels = np.concatenate([labels["test"], y])

        def add(question, result, check=check):
            compared.append({"check": check, "question": question, **result})

        def area(part):
            """AUROC of the warning score for wrong answers inside `part` of the Vietnam images."""
            w, v, s = wrong[part], values[part], strata[part]
            if w.all() or not w.any():
                return {"value": np.nan, "ci_low": np.nan, "ci_high": np.nan}
            mixed = np.char.add(s, w.astype(int).astype(str))
            return bootstrap(lambda rows: auroc_fast(w[rows], v[rows]), mixed, samples)

        add("wrong against right answers", area(np.ones(len(y), dtype=bool)))
        add("wrong against right, same label", bootstrap(
            lambda rows: same_group_auroc(wrong[rows], values[rows], y[rows]),
            np.char.add(strata, wrong.astype(int).astype(str)), samples))  # fmt: skip
        add("wrong against right, pneumonia only", area(y))
        add("wrong against right, no finding only", area(~y))
        for name, part in (
            ("all", np.ones(len(both), dtype=bool)),
            ("pneumonia", both_labels),
            ("no pneumonia", ~both_labels),
        ):
            o, v = origin[part], both[part]
            add(f"Vietnam against Guangzhou, {name}",
                bootstrap(lambda rows, o=o, v=v: auroc_fast(o[rows], v[rows]), o, samples))  # fmt: skip

    gain = extra_warnings(model, simple, strata, samples)
    compared.append({"check": "fingerprint - simple check", "question": "warned Vietnam images", **gain})
    shares, compared = pd.DataFrame(shares), pd.DataFrame(compared)

    def share(check, hospital):
        rows = (shares["check"] == check) & (shares["hospital"] == hospital) & (shares["images"] == "all")
        return float(shares.loc[rows, "share_warned"].iloc[0])

    def result(question):
        rows = (compared["check"] == "fingerprint") & (compared["question"] == question)
        return compared[rows].iloc[0].to_dict()

    noticed = {
        check: notices(share(check, "vietnam"), share(check, "guangzhou test"))
        for check in ("fingerprint", "simple check")
    }
    answers = {
        "notices_other_hospital": noticed["fingerprint"],
        "simple_check_notices": noticed["simple check"],
        "beats_simple_check": beats(gain),
        "catches_wrong_answers": catches(result("wrong against right answers")),
    }
    same_label = result("wrong against right, same label")
    answers["may_only_react_to_pneumonia"] = not same_label["ci_low"] > 0.50
    return shares, compared, {**answers, **what_follows(answers, same_label)}


# --- run ----------------------------------------------------------------------------------------


def check_old_scores(areas: pd.DataFrame, saved: pd.DataFrame) -> None:
    """Stops if a model does not score as in the outside-hospital test."""
    saved = saved[saved["group"] == "baseline"]
    both = areas.merge(saved, on=["target", "seed"], suffixes=("", "_saved"))
    if len(both) != 2 * len(SEEDS):
        raise SystemExit("The saved scores of the outside test are incomplete. No result was saved.")
    if not (both["auroc"] - both["auroc_saved"]).abs().max() <= TOLERANCE:
        raise SystemExit("The models do not score as in the outside test. No result was saved.")


def main():
    out = RESULTS / "warning"
    if out.exists():
        raise SystemExit("The warning test has already been run. Its results are computed only once.")
    tables = {name: pd.read_csv(SOURCE.with_name(f"{name}.csv")) for name in GUANGZHOU}
    outside = pd.concat([outside_table(s).assign(part=s) for s in VIETNAM], ignore_index=True)
    paths = {name: [GUANGZHOU_IMAGES / n for n in t["Image Index"]] for name, t in tables.items()}
    paths["vietnam"] = [EXTERNAL / "images" / n for n in outside["Image Index"]]
    if {name: len(p) for name, p in paths.items()} != EXPECTED:
        raise SystemExit("The image lists are not those of the plan. Nothing was scored.")
    needed = [p for group in paths.values() for p in group]
    needed += [OLD_SCORES, *(baseline_checkpoint(seed) for seed in SEEDS)]
    if missing := sum(not p.exists() for p in needed):
        raise SystemExit(f"{missing} files are missing. Nothing was scored.")
    labels = {
        "test": tables["test"]["Pneumonia"].to_numpy() > 0.5,
        "vietnam": outside["primary"].to_numpy() > 0.5,
    }
    groups = outside["part"].to_numpy().astype(str)

    pixels, numbers = {}, {}
    for name, files in paths.items():
        print(f"Reading: {name}", flush=True)
        pixels[name], shape = read_images(files)
        numbers[name] = simple_numbers(pixels[name], shape)
    middle, spread = numbers["train"].mean(0), numbers["train"].std(0)
    simple = warning_scores({name: (rows - middle) / spread for name, rows in numbers.items()})

    logits, model_scores, areas = {}, {}, []
    for seed in SEEDS:
        print(f"Model {seed}: fingerprints and distances", flush=True)
        model = load_model(baseline_checkpoint(seed))
        read = {name: read_model(model, images) for name, images in pixels.items()}
        logits[seed] = {name: values[0] for name, values in read.items()}
        model_scores[seed] = warning_scores({name: values[1] for name, values in read.items()})
        official = groups == "test"
        areas += [
            {"target": "internal", "seed": seed, "auroc": auroc_fast(labels["test"], logits[seed]["test"])},
            {"target": "primary", "seed": seed,
             "auroc": auroc_fast(labels["vietnam"][official], logits[seed]["vietnam"][official])},
        ]  # fmt: skip
    check_old_scores(pd.DataFrame(areas), pd.read_csv(OLD_SCORES))

    print("The models score as before. Computing the intervals", flush=True)
    shares, compared, answers = [], [], {}
    for seed in SEEDS:
        results = analyse(labels, groups, logits[seed], model_scores[seed], simple, SAMPLES)
        shares.append(results[0].assign(seed=seed))
        compared.append(results[1].assign(seed=seed))
        answers[str(seed)] = results[2]
    shares, compared = pd.concat(shares), pd.concat(compared)

    out.mkdir(parents=True)
    shares.round(4).to_csv(out / "shares.csv", index=False)
    compared.round(4).to_csv(out / "comparisons.csv", index=False)
    record = {
        "demo_model": answers[str(DEMO_SEED)],
        "other_runs": {s: a for s, a in answers.items() if s != str(DEMO_SEED)},
    }
    (out / "verdict.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    for table in (shares, compared):
        demo = table[table["seed"] == DEMO_SEED].drop(columns="seed")
        print(demo.round(3).to_string(index=False), end="\n\n")
    print("VERDICT BY THE WRITTEN RULES (demo model)")
    for question, answer in record["demo_model"].items():
        print(f"  {question}: {answer}")


if __name__ == "__main__":
    main()
