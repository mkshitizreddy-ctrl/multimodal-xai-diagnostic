import numpy as np
import pandas as pd
import pytest

from src.outside import repeat_test
from src.outside.repeat_test import MODELS_USED, SPLITS, analyse, average_gain, check_old_scores, verdict


@pytest.mark.parametrize(
    "low, high, improved, lowest, expected",
    [
        (0.005, 0.04, 8, 0.01, "repeated"),
        (0.005, 0.015, 9, 0.01, "repeated, but small"),
        (0.005, 0.04, 7, 0.01, "unclear"),
        (0.005, 0.04, 9, -0.001, "unclear"),
        (-0.01, 0.04, 9, 0.01, "unclear"),
        (-0.03, 0.01, 3, -0.02, "not repeated"),
    ],
)
def test_verdict_follows_the_written_table(low, high, improved, lowest, expected):
    result = {"ci_low": low, "ci_high": high, "runs_improved": improved, "lowest_group": lowest}
    assert verdict(result) == expected


def invented(chest):
    rng = np.random.default_rng(0)
    labels = {"holdout": rng.random(1200) < 0.15, "test": rng.random(700) < 0.15}
    strength = {"chest": chest, "guangzhou": 1.0, "imagenet": 0.5}
    scores = {
        split: {
            (start, size): y * strength[start] + rng.normal(size=(9, len(y))) for start, size in MODELS_USED
        }
        for split, y in labels.items()
    }
    return labels, scores


@pytest.mark.parametrize("chest, expected", [(1.8, "repeated"), (0.3, "not repeated")])
def test_analysis_finds_the_built_in_answer(chest, expected):
    compared, answer = analyse(*invented(chest), 100)
    assert answer == expected
    assert len(compared) == 12 and (compared["role"] == "main").sum() == 1


def test_both_groups_weigh_the_same():
    labels, scores = invented(1.8)
    groups = [(labels[s], scores[s]["chest", "100"], scores[s]["guangzhou", "100"]) for s in SPLITS]
    alone = [average_gain([group], 95, 2)["value"] for group in groups]
    both = average_gain(groups, 95, 2)
    assert both["value"] == pytest.approx(np.mean(alone))
    assert both["lowest_group"] == pytest.approx(min(alone))


def test_changed_old_scores_stop_the_script():
    rows = [
        {"split": split, "start": start, "local_images": size, "run": run, "auroc": 0.7}
        for split in SPLITS
        for start, size in MODELS_USED
        for run in range(9)
    ]
    table = pd.DataFrame(rows)
    saved = table[table["start"] != "chest"].assign(condition="original")
    saved["local_images"] = saved["local_images"].astype(int)
    check_old_scores(table, saved)
    with pytest.raises(SystemExit, match="incomplete"):
        check_old_scores(table, saved.iloc[1:])
    with pytest.raises(SystemExit, match="do not score"):
        check_old_scores(table, saved.assign(auroc=0.71))


def test_results_are_computed_only_once(monkeypatch, tmp_path):
    monkeypatch.setattr(repeat_test, "RESULTS", tmp_path)
    (tmp_path / "repeat").mkdir()
    (tmp_path / "repeat" / "comparisons.csv").touch()
    with pytest.raises(SystemExit, match="only once"):
        repeat_test.main()
