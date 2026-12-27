"""Test the 12 lung-comparison models on children from an outside hospital (VinDr-PCXR).

Each model sees the kind of input it was trained with: full images for `baseline` and
`random_background`, the dilated lung mask for `thorax_only`, the centred box for `fixed_box`.
The same images go through the same resize, normalisation and lung segmenter as the Kermany images.

Fixed before the first run: the primary comparison is `thorax_only` minus `baseline` in AUROC on the
`primary` outcome (see data/scripts/prepare_vindr_pcxr.py), averaged over three seeds, with a paired
bootstrap over images. Decision thresholds come from the Kermany validation split (largest Youden
index) and are not adjusted on the outside data.

Scores for single outside images are written only under data/external/ (gitignored); the output
folder receives totals.

Usage (after prepare_vindr_pcxr.py):
    python src/explain/external_eval.py --split test
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.scripts.audit_dataset import patient_key
from data.scripts.prepare_vindr_pcxr import OUTCOMES
from src.data.dataset import ChestXrayDataset
from src.data.lung_masking import centered_box
from src.explain.external_eval_utils import auroc_fast, paired_bootstrap, sens_spec, youden_threshold
from src.explain.outline_control_eval import GROUPS, SEEDS, load_yaml
from src.explain.shortcut_audit import load_or_compute_masks
from src.explain.shortcut_audit_utils import dilate_mask
from src.models.vision_encoder import ChestXrayVisionModel

BASE = "data/processed_patient_disjoint_dedup_rho_v1_0"


class KeepRegion(Dataset):
    """Images with everything outside `keep` set to mid-gray (0 after normalisation)."""

    def __init__(self, base, keep):
        self.base, self.keep = base, keep

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        image = self.base[i][0]
        if self.keep is None:
            return image
        keep = self.keep if self.keep.ndim == 2 else self.keep[i]
        return image * torch.from_numpy(keep.astype(np.float32))


def predict(checkpoint_path: Path, dataset, device) -> np.ndarray:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = ChestXrayVisionModel(num_classes=1, pretrained=False, use_cbam=checkpoint.get("use_cbam", False))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    with torch.no_grad():
        batches = [model(x.to(device)).reshape(-1).float().cpu().numpy() for x in DataLoader(dataset, 32)]
    return np.concatenate(batches)


def main():
    parser = argparse.ArgumentParser(description="Outside-hospital test of the lung-comparison models.")
    parser.add_argument("--external-dir", type=Path, default=Path("data/external/vindr-pcxr-prepared"))
    parser.add_argument("--split", choices=("test", "train"), default="test")
    parser.add_argument("--output-dir", type=Path, default=Path("docs/external_test"))
    parser.add_argument("--mask-dilation", type=float, default=8.0)
    parser.add_argument("--lung-threshold", type=float, default=0.3)
    parser.add_argument("--box-fraction", type=float, default=0.72)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    size = int(load_yaml("configs/vision_patient_disjoint_dedup_rho_v1_0.yaml")["data"]["image_size"])

    def load(csv_path, image_dir):
        table = pd.read_csv(csv_path)
        classes = ["Pneumonia"] if "Pneumonia" in table else ["versus_all"]
        return ChestXrayDataset(str(csv_path), str(image_dir), classes, [], image_size=size)

    sets = {
        "val": (load(f"{BASE}/val.csv", "data/raw/images"), Path("data/lung_masks/val.npz")),
        "internal": (load(f"{BASE}/test.csv", "data/raw/images"), Path("data/lung_masks/test.npz")),
        "external": (
            load(args.external_dir / f"{args.split}.csv", args.external_dir / "images"),
            args.external_dir / f"lung_masks_{args.split}.npz",
        ),
    }
    box = centered_box(size, args.box_fraction)
    masks, quality = {}, {}
    for name, (dataset, path) in sets.items():
        raw = load_or_compute_masks(path, dataset, len(dataset), size, args.lung_threshold, False)
        area = raw.reshape(len(raw), -1).mean(axis=1)
        quality[name] = {
            "images": len(raw),
            "median_lung_area": round(float(np.median(area)), 3),
            "lung_area_below_10_percent": int((area < 0.10).sum()),
        }
        masks[name] = np.stack([dilate_mask(m, args.mask_dilation) for m in raw]) > 0.5

    scores = {name: {} for name in sets}
    for group, directory in GROUPS.items():
        for seed in SEEDS:
            print(f"=== {group} seed {seed} ===")
            checkpoint = Path(directory(seed)) / "best_model.pth"
            for name, (dataset, _path) in sets.items():
                keep = {"thorax_only": masks[name], "fixed_box": box}.get(group)
                scores[name][group, seed] = predict(checkpoint, KeepRegion(dataset, keep), device)

    external = sets["external"][0].df
    per_image = pd.DataFrame({f"{g}_s{s}": v for (g, s), v in scores["external"].items()})
    per_image.insert(0, "Image Index", external["Image Index"])
    per_image.to_csv(args.external_dir / f"scores_{args.split}.csv", index=False)

    truth = {name: sets[name][0].df["Pneumonia"].to_numpy() > 0.5 for name in ("val", "internal")}
    targets = {"internal": (truth["internal"], np.ones(len(truth["internal"]), dtype=bool), "internal")}
    # Sensitivity analysis: Normal files whose IM number also occurs in training or validation left out.
    seen = pd.concat([pd.read_csv(f"{BASE}/{s}.csv")["Image Index"] for s in ("train", "val")])
    earlier = set(seen.map(patient_key))
    unique = np.array([patient_key(n) not in earlier for n in sets["internal"][0].df["Image Index"]])
    targets["internal_unshared_ids"] = (truth["internal"], unique, "internal")
    for outcome in OUTCOMES:
        values = external[outcome].to_numpy()
        targets[outcome] = (values > 0.5, ~np.isnan(values), "external")

    rows, comparisons = [], []
    for target, (labels, used, source) in targets.items():
        y = labels[used]
        for (group, seed), values in scores[source].items():
            threshold = youden_threshold(truth["val"], scores["val"][group, seed])
            sensitivity, specificity = sens_spec(y, values[used], threshold)
            rows.append(
                {"target": target, "group": group, "seed": seed, "auroc": auroc_fast(y, values[used]),
                 "sensitivity": sensitivity, "specificity": specificity,
                 "pneumonia": int(y.sum()), "comparison": int((~y).sum())}
            )  # fmt: skip
        stacked = {g: np.stack([scores[source][g, s][used] for s in SEEDS]) for g in GROUPS}
        for group in GROUPS:
            if group != "baseline":
                result = paired_bootstrap(y, stacked[group], stacked["baseline"], args.bootstrap)
                comparisons.append({"target": target, "comparison": f"{group} - baseline", **result})

    out = args.output_dir / args.split
    out.mkdir(parents=True, exist_ok=True)
    table, compared = pd.DataFrame(rows), pd.DataFrame(comparisons)
    table.to_csv(out / "per_model.csv", index=False)
    summary = table.groupby(["target", "group"], sort=False)[["auroc", "sensitivity", "specificity"]]
    summary = summary.agg(["mean", "std"]).round(4)
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.reset_index().to_csv(out / "summary.csv", index=False)
    compared.round(4).to_csv(out / "comparisons.csv", index=False)
    (out / "run_info.json").write_text(json.dumps({"lung_masks": quality, **{
        "bootstrap": args.bootstrap, "seeds": SEEDS, "box_fraction": args.box_fraction,
        "mask_dilation_px": args.mask_dilation}}, indent=2), encoding="utf-8")  # fmt: skip
    print(summary.to_string(), compared.round(4).to_string(index=False), json.dumps(quality), sep="\n\n")


if __name__ == "__main__":
    main()
