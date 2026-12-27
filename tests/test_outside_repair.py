import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from data.scripts import split_vindr_train
from data.scripts.split_vindr_train import choose_holdout
from src.outside import common, final_test, find_cause, repair
from src.outside.image_changes import (
    CONDITIONS,
    centred_window,
    change,
    framing_window,
    grey_histogram,
    lung_box,
    match_brightness,
)


def test_holdout_keeps_the_class_shares_and_is_repeatable():
    labels = np.repeat([0.0, 1.0], [80, 20])
    first = choose_holdout(labels, 0.2, 0)
    assert first[:80].sum() == 16 and first[80:].sum() == 4
    np.testing.assert_array_equal(first, choose_holdout(labels, 0.2, 0))


def test_lung_box_and_small_masks():
    mask = np.zeros((10, 20))
    mask[2:8, 5:15] = 1
    np.testing.assert_allclose(lung_box(mask), [0.25, 0.2, 0.75, 0.8])
    assert lung_box(np.zeros((10, 10))) is None


def test_framing_moves_the_lungs_to_the_reference_place():
    lungs, reference = np.array([0.4, 0.4, 0.6, 0.6]), np.array([0.1, 0.2, 0.9, 0.8])
    window = framing_window(lungs, reference)
    moved = (lungs[:2] - window[:2]) / (window[2:] - window[:2])
    np.testing.assert_allclose(moved, reference[:2])
    np.testing.assert_allclose(framing_window(reference, reference), [0, 0, 1, 1], atol=1e-12)
    centred = centred_window(window)
    np.testing.assert_allclose(centred[2:] - centred[:2], window[2:] - window[:2])
    np.testing.assert_allclose(centred[:2] + centred[2:], [1, 1])


def test_brightness_follows_the_reference():
    rng = np.random.default_rng(0)
    dark, bright = rng.integers(0, 100, (64, 64)), rng.integers(120, 256, (64, 64))
    matched = match_brightness(dark.astype(np.uint8), grey_histogram(bright))
    assert abs(matched.mean() - bright.mean()) < 2
    same = match_brightness(bright.astype(np.uint8), grey_histogram(bright))
    np.testing.assert_array_equal(same, bright)


def test_every_condition_returns_a_square_image_and_original_is_unchanged():
    pixels = np.random.default_rng(0).integers(0, 256, (224, 224), dtype=np.uint8)
    box = np.array([0.1, 0.1, 0.9, 0.9])
    for condition in CONDITIONS:
        out = change(Image.fromarray(pixels), condition, box / 2 + 0.2, box, grey_histogram(pixels))
        assert out.shape == (224, 224) and out.dtype == np.uint8
        if condition == "original":
            np.testing.assert_array_equal(out, pixels)
    with pytest.raises(ValueError):
        change(Image.fromarray(pixels), "sharpen", None, box, None)


def test_draws_are_shared_by_both_starts_and_keep_the_share():
    labels = np.repeat([True, False], [150, 850])
    first = repair.draw(labels, "100", 3)
    assert len(set(first)) == 100 and labels[first].sum() == 15
    np.testing.assert_array_equal(first, repair.draw(labels, "100", 3))
    assert set(first) != set(repair.draw(labels, "100", 4))
    assert len(repair.draw(labels, "all", 0)) == 1000


def test_batches_use_every_image_before_repeating():
    assert repair.step_count(100) == 300 and repair.step_count(4800) == 1500
    used = np.concatenate(list(repair.batches(64, 4, np.random.default_rng(0))))
    assert sorted(used[:64]) == list(range(64)) and sorted(used[64:]) == list(range(64))


def test_sensitivity_at_fixed_specificity():
    labels = np.repeat([False, True], [100, 10])
    scores = np.concatenate([np.arange(100.0), np.full(5, 95.0), np.full(5, 5.0)])
    assert final_test.sensitivity_at(labels, scores) == 0.5


@pytest.fixture
def small_study(tmp_path, monkeypatch):
    """The whole pipeline on invented images, with a tiny model instead of DenseNet."""
    external = tmp_path / "external"
    (external / "images").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for split, count in (("train", 60), ("test", 20)):
        labels = (np.arange(count) % 4 == 0).astype(float)
        names = [f"{split}{i}.png" for i in range(count)]
        for name, label in zip(names, labels):
            pixels = rng.integers(0, 120, (40, 40)) + int(label) * 100
            Image.fromarray(pixels.astype(np.uint8)).save(external / "images" / name)
        table = pd.DataFrame({"primary": labels, "versus_all": labels, "Image Index": names})
        table.loc[1, "primary"] = np.nan
        table.to_csv(external / f"{split}.csv", index=False)

    class Tiny(torch.nn.Module):
        def __init__(self, num_classes=1, pretrained=False, use_cbam=False):
            super().__init__()
            self.head = torch.nn.Linear(3, num_classes)

        def forward(self, x):
            return self.head(x.mean(dim=(2, 3)))

    for module in (common, repair):
        monkeypatch.setattr(module, "ChestXrayVisionModel", Tiny)
    base = tmp_path / "base.pth"
    torch.save({"model_state_dict": Tiny().state_dict(), "use_cbam": True}, base)
    for module in (common, repair, find_cause, final_test):
        monkeypatch.setattr(module, "baseline_checkpoint", lambda seed: base)
    monkeypatch.setattr(common, "EXTERNAL", external)
    monkeypatch.setattr(common, "MODELS", tmp_path / "models")
    monkeypatch.setattr(
        common,
        "lung_boxes",
        lambda split: dict.fromkeys(pd.read_csv(external / f"{split}.csv")["Image Index"]),
    )
    monkeypatch.setattr(find_cause, "lung_boxes", common.lung_boxes)
    monkeypatch.setattr(
        common, "guangzhou_reference", lambda: (np.array([0.1, 0.1, 0.9, 0.9]), np.full(256, 1 / 256))
    )
    budgets = {"12": 2, "all": 1}
    for module in (repair, final_test):
        monkeypatch.setattr(module, "BUDGETS", budgets)
    monkeypatch.setattr(repair, "MIN_STEPS", 2)
    monkeypatch.setattr(repair, "PASSES", 1)
    for module in (find_cause, final_test):
        monkeypatch.setattr(module, "RESULTS", tmp_path / "results")
    monkeypatch.setattr("sys.argv", ["x", "--external-dir", str(external), "--max-distance", "0"])
    return tmp_path


def test_pipeline_runs_once_in_the_planned_order(small_study):
    with pytest.raises(SystemExit):
        final_test.main()
    split_vindr_train.main()
    pool, holdout = (pd.read_csv(small_study / "external" / f"{n}.csv") for n in ("pool", "holdout"))
    assert not set(pool["Image Index"]) & set(holdout["Image Index"])
    assert len(pool) + len(holdout) == 59
    find_cause.main()
    repair.main()
    assert len(list((small_study / "models").glob("*.pth"))) == 6
    final_test.main()
    table = pd.read_csv(small_study / "results" / "final" / "per_model.csv")
    assert set(table["split"]) == {"holdout", "test"}
    assert not any("png" in p.read_text() for p in (small_study / "results").rglob("*.csv"))
    with pytest.raises(SystemExit, match="already"):
        final_test.main()
