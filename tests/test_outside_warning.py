import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.models.vision_encoder import ChestXrayVisionModel
from src.outside import warning_test
from src.outside.warning_test import (
    analyse,
    beats,
    catches,
    check_old_scores,
    distance,
    notices,
    read_model,
    simple_numbers,
    warning_level,
    what_follows,
)


@pytest.mark.parametrize(
    "vietnam, guangzhou, expected",
    [
        (0.80, 0.08, "good"),
        (0.79, 0.05, "unclear"),
        (0.95, 0.09, "unclear"),
        (0.95, 0.11, "failed"),
        (0.49, 0.05, "failed"),
    ],
)
def test_question_1_follows_the_written_table(vietnam, guangzhou, expected):
    assert notices(vietnam, guangzhou) == expected


@pytest.mark.parametrize(
    "rule, value, low, high, expected",
    [
        (beats, 0.12, 0.05, 0.19, "good"),
        (beats, 0.08, 0.03, 0.13, "unclear"),
        (beats, 0.12, -0.01, 0.25, "unclear"),
        (beats, 0.04, 0.01, 0.09, "failed"),
        (catches, 0.62, 0.58, 0.66, "good"),
        (catches, 0.58, 0.54, 0.62, "unclear"),
        (catches, 0.55, 0.51, 0.59, "failed"),
    ],
)
def test_questions_2_and_3_follow_the_written_table(rule, value, low, high, expected):
    assert rule({"value": value, "ci_low": low, "ci_high": high}) == expected


@pytest.mark.parametrize(
    "first, second, third, simple, same_label_low, demo, linked",
    [
        ("good", "good", "good", "good", 0.52, "fingerprint", True),
        ("good", "good", "good", "good", 0.49, "fingerprint", False),
        ("good", "good", "unclear", "good", 0.52, "fingerprint", False),
        ("good", "failed", "good", "good", 0.52, "simple check", False),
        ("good", "unclear", "good", "failed", 0.52, "fingerprint", True),
        ("unclear", "good", "good", "good", 0.52, "no warning", False),
    ],
)
def test_what_follows(first, second, third, simple, same_label_low, demo, linked):
    answers = {
        "notices_other_hospital": first,
        "beats_simple_check": second,
        "catches_wrong_answers": third,
        "simple_check_notices": simple,
    }
    result = what_follows(answers, {"ci_low": same_label_low})
    assert result == {"demo_gets": demo, "demo_may_link_warning_to_wrong_answers": linked}


def test_distance_is_that_of_the_chosen_neighbour():
    rng = np.random.default_rng(0)
    known, new = rng.normal(size=(50, 4)), rng.normal(size=(300, 4))
    expected = np.sort(np.linalg.norm(new[:, None] - known, axis=2), axis=1)[:, 9]
    assert distance(known, new, 10) == pytest.approx(expected)


def test_level_leaves_at_most_five_percent_above_it():
    scores = np.random.default_rng(0).permutation(932).astype(float)
    level = warning_level(scores)
    assert (scores > level).sum() == 46  # 5% of 932 is 46.6
    assert (scores > level - 1).mean() > 0.05


def test_simple_numbers():
    pixels = np.zeros((1, 4, 4), dtype=np.uint8)
    pixels[0, :2] = 100
    assert simple_numbers(pixels, np.array([1.5])).tolist() == [[50.0, 50.0, 1.5]]


def test_fingerprint_reads_four_depths_and_leaves_the_score_unchanged():
    torch.manual_seed(0)
    model = ChestXrayVisionModel(num_classes=1, pretrained=False, use_cbam=True).eval()
    pixels = np.random.default_rng(0).integers(0, 256, (3, 224, 224), dtype=np.uint8)
    logits, prints = read_model(model, pixels)
    assert prints.shape == (3, 256 + 512 + 1024 + 1024)
    for part in np.split(prints, [256, 768, 1792], axis=1):
        assert np.linalg.norm(part, axis=1) == pytest.approx(np.ones(3), abs=1e-4)
    where = next(model.parameters()).device
    x = (torch.from_numpy(pixels).float() / 255 - 0.5) / 0.25
    with torch.no_grad():
        x = x[:, None].expand(-1, 3, -1, -1).to(where)
        plain = model(x).reshape(-1).cpu().numpy()
        last = model.classifier[:3](model.cbam(model.features(x))).cpu().numpy()
    assert logits == pytest.approx(plain, abs=1e-4)
    last /= np.linalg.norm(last, axis=1, keepdims=True)
    assert prints[:, 1792:] == pytest.approx(last, abs=1e-4)


def invented(far: float, wrong_shift: float, pneumonia_shift: float = 0.0, simple_far: float = 0.0):
    """Made-up scores: Vietnam lies `far` away, wrong answers and pneumonia a little further."""
    rng = np.random.default_rng(0)
    labels = {"test": rng.random(1100) < 0.7, "vietnam": rng.random(2200) < 0.3}
    wrong = np.where(labels["vietnam"], rng.random(2200) < 0.8, rng.random(2200) < 0.1)
    logits = {
        "test": np.where(labels["test"], 1.0, -1.0),
        "vietnam": np.where(labels["vietnam"] ^ wrong, 1.0, -1.0),
    }
    logits["test"][:20] *= -1

    def scores(shift):
        return {
            "val": rng.normal(size=900),
            "test": rng.normal(size=1100),
            "vietnam": rng.normal(size=2200) + shift,
        }

    model = scores(far + wrong_shift * wrong + pneumonia_shift * labels["vietnam"])
    groups = np.where(rng.random(2200) < 0.5, "holdout", "test")
    return labels, groups, logits, model, scores(simple_far)


def test_analysis_finds_a_useful_warning():
    shares, compared, answers = analyse(*invented(far=3.5, wrong_shift=1.0), samples=60)
    assert answers == {
        "notices_other_hospital": "good",
        "simple_check_notices": "failed",
        "beats_simple_check": "good",
        "catches_wrong_answers": "good",
        "may_only_react_to_pneumonia": False,
        "demo_gets": "fingerprint",
        "demo_may_link_warning_to_wrong_answers": True,
    }
    assert len(shares) == 2 * 15 and len(compared) == 2 * 7 + 1
    assert not compared[["value", "ci_low", "ci_high"]].isna().any().any()


def test_a_warning_that_only_reacts_to_pneumonia_is_found_out():
    answers = analyse(*invented(far=3.5, wrong_shift=0.0, pneumonia_shift=1.5), samples=60)[2]
    assert answers["catches_wrong_answers"] == "good"
    assert answers["may_only_react_to_pneumonia"]
    assert not answers["demo_may_link_warning_to_wrong_answers"]


def test_an_equal_simple_check_wins():
    answers = analyse(*invented(far=4.0, wrong_shift=0.0, simple_far=4.0), samples=60)[2]
    assert answers["beats_simple_check"] == "failed" and answers["demo_gets"] == "simple check"


def test_changed_old_scores_stop_the_script():
    areas = pd.DataFrame(
        [{"target": t, "seed": s, "auroc": 0.7} for t in ("internal", "primary") for s in (42, 123, 2024)]
    )
    saved = areas.assign(group="baseline")
    check_old_scores(areas, saved)
    with pytest.raises(SystemExit, match="incomplete"):
        check_old_scores(areas, saved.iloc[1:])
    with pytest.raises(SystemExit, match="do not score"):
        check_old_scores(areas, saved.assign(auroc=0.71))


def test_results_are_computed_only_once(monkeypatch, tmp_path):
    monkeypatch.setattr(warning_test, "RESULTS", tmp_path)
    (tmp_path / "warning").mkdir()
    with pytest.raises(SystemExit, match="only once"):
        warning_test.main()


def test_whole_run_on_made_up_pictures(monkeypatch, tmp_path, capsys):
    rng = np.random.default_rng(0)
    home, away = tmp_path / "home", tmp_path / "away"
    (away / "images").mkdir(parents=True)
    home.mkdir()

    def pictures(folder, prefix, count, label):
        names = [f"{prefix}{i}.png" for i in range(count)]
        for name in names:
            size = (40, int(rng.integers(40, 80)))
            Image.fromarray(rng.integers(0, 256, size, dtype=np.uint8)).save(folder / name)
        return pd.DataFrame({"Image Index": names, label: np.arange(count) % 2})

    for name, count in (("train", 14), ("val", 8), ("test", 8)):
        pictures(home, name, count, "Pneumonia").to_csv(home / f"{name}.csv", index=False)
    for name in ("holdout", "test"):
        pictures(away / "images", name, 8, "primary").to_csv(away / f"{name}.csv", index=False)
    expected = {"train": 14, "val": 8, "test": 8, "vietnam": 16}

    torch.manual_seed(0)
    model = ChestXrayVisionModel(num_classes=1, pretrained=False)
    saved = tmp_path / "saved.csv"
    saved.touch()
    for name, value in {
        "RESULTS": tmp_path, "EXTERNAL": away, "GUANGZHOU_IMAGES": home, "SOURCE": home / "train.csv",
        "OLD_SCORES": saved, "EXPECTED": expected, "SAMPLES": 5,
        "baseline_checkpoint": lambda seed: saved, "load_model": lambda path: model,
        "outside_table": lambda split: pd.read_csv(away / f"{split}.csv"),
        "check_old_scores": lambda areas, old: None,
    }.items():  # fmt: skip
        monkeypatch.setattr(warning_test, name, value)
    real_csv = pd.read_csv
    monkeypatch.setattr(pd, "read_csv", lambda path: None if path == saved else real_csv(path))
    answers = {"read": 0}
    real_read = warning_test.read_model

    def half_wrong(net, pixels):
        """Random weights can call every picture the same, so that scores are spread around zero."""
        logits, prints = real_read(net, pixels)
        answers["read"] += 1
        return logits - np.median(logits), prints

    monkeypatch.setattr(warning_test, "read_model", half_wrong)
    warning_test.main()
    assert answers["read"] == 12
    written = {p.name for p in (tmp_path / "warning").iterdir()}
    assert written == {"shares.csv", "comparisons.csv", "verdict.json"}
    record = json.loads((tmp_path / "warning" / "verdict.json").read_text())
    assert set(record["other_runs"]) == {"123", "2024"}
    assert ".png" not in "".join(p.read_text() for p in (tmp_path / "warning").iterdir())
    assert "VERDICT BY THE WRITTEN RULES" in capsys.readouterr().out
