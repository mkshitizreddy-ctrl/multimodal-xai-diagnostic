import numpy as np
import pytest

from src.outside import few_labels_test
from src.outside.few_labels_test import SIZES, analyse, checkpoint, unseen_images, verdict
from src.outside.repair import draw


def test_no_image_of_a_run_or_its_look_alike_is_scored():
    labels = np.random.default_rng(0).random(2000) < 0.15
    used = np.concatenate([draw(labels, size, 3) for size in SIZES])
    free = np.setdiff1d(np.arange(2000), used)
    unseen = unseen_images(labels, [(used[0], free[0]), (free[1], free[2])], 3)
    assert not unseen[used].any() and not unseen[free[0]]
    assert unseen[free[1:]].all()


def test_only_the_new_start_gets_new_files():
    new = {checkpoint("chest", size, run) for size in SIZES for run in range(9)}
    assert len(new) == 18 and {path.parent.name for path in new} == {"few_labels_test"}
    assert checkpoint("guangzhou", "100", 0).parent.name == "outside_repair"


@pytest.mark.parametrize(
    "low, high, improved, worse, expected",
    [
        (0.005, 0.04, 8, 1, "better"),
        (0.005, 0.015, 9, 0, "better, but small"),
        (0.005, 0.04, 7, 2, "unclear"),
        (-0.04, -0.01, 1, 8, "worse"),
        (-0.04, -0.01, 2, 7, "no useful gain"),
        (-0.02, 0.015, 4, 5, "no useful gain"),
        (-0.02, 0.04, 8, 1, "unclear"),
    ],
)
def test_verdict_follows_the_written_table(low, high, improved, worse, expected):
    result = {"ci_low": low, "ci_high": high, "runs_improved": improved, "runs_worse": worse}
    assert verdict(result) == expected


def test_analysis_finds_the_built_in_answer_and_ignores_seen_images():
    rng, count = np.random.default_rng(0), 1500
    labels = rng.random(count) < 0.3
    unseen = rng.random((9, count)) < 0.8

    def scores(distance):
        values = labels * distance + rng.normal(size=(9, count))
        return np.where(unseen, values, np.where(labels, -99, 99))  # seen images would ruin the score

    given = {("guangzhou", "0"): scores(0.5)}
    for size, chest in (("100", 0.5), ("500", 1.5)):
        given |= {("chest", size): scores(chest), ("guangzhou", size): scores(1.0)}
        given["imagenet", size] = scores(0.5)
    compared, totals, answers = analyse(labels, unseen, given, 100)
    assert answers == {"100": "worse", "500": "better"}
    assert len(compared) == 4 and len(totals) == 7
    assert totals["auroc_min"].min() > 0.5


def test_results_are_computed_only_once(monkeypatch, tmp_path):
    monkeypatch.setattr(few_labels_test, "RESULTS", tmp_path)
    (tmp_path / "few_labels").mkdir()
    (tmp_path / "few_labels" / "comparisons.csv").touch()
    with pytest.raises(SystemExit, match="only once"):
        few_labels_test.main()
