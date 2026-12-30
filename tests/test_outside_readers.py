import numpy as np
import pandas as pd
import pytest

from src.explain.external_eval_utils import auroc_fast
from src.outside import reader_test
from src.outside.reader_test import age_in_years, patient_check, reader_comparison, same_group_auroc, verdict


@pytest.fixture(autouse=True)
def few_draws(monkeypatch):
    monkeypatch.setattr(reader_test.bootstrap, "__defaults__", (200, 0))


def made_up(cutoffs, sicker=0.0, count=6000):
    """Images with a hidden severity; each radiologist calls pneumonia above an own cutoff."""
    rng = np.random.default_rng(0)
    readers = rng.choice(list("ABCDEF"), count)
    severity = rng.normal(size=count) + sicker * np.isin(readers, ["D", "E"])
    labels = severity > np.array([cutoffs[r] for r in readers])
    scores = np.stack([severity + rng.normal(size=count) for _ in range(3)])
    return labels, readers, scores


def test_same_group_auroc_on_a_small_example():
    labels = np.array([True, False, True, False])
    scores = np.array([2.0, 1.0, 4.0, 3.0])
    groups = np.array(["A", "A", "B", "B"])
    assert auroc_fast(labels, scores) == 0.75
    assert same_group_auroc(labels, scores, groups) == 1.0
    assert same_group_auroc(labels, scores, np.repeat("A", 4)) == 0.75


def test_different_cutoffs_are_found_and_equal_ones_are_not():
    strict_and_lenient = {"A": 1.6, "B": 1.6, "C": 1.6, "D": 0.0, "E": 0.0, "F": 1.6}
    labels, readers, scores = made_up(strict_and_lenient)
    found, patients = reader_comparison(labels, readers, scores), patient_check(readers, scores)
    assert found["ci_low"] > 0 and patients["ci_high"] < 0.55
    assert verdict(found, patients) == "for"

    labels, readers, scores = made_up(dict.fromkeys("ABCDEF", 1.0))
    assert abs(reader_comparison(labels, readers, scores)["value"]) < 0.02


def test_patient_check_notices_sicker_children():
    _labels, readers, scores = made_up(dict.fromkeys("ABCDEF", 1.0), sicker=1.0)
    assert patient_check(readers, scores)["ci_low"] > 0.55


@pytest.mark.parametrize(
    "low, high, smallest, patients_high, expected",
    [
        (0.01, 0.06, 0.02, 0.52, "for"),
        (0.01, 0.06, 0.02, 0.60, "mixed"),
        (0.01, 0.02, 0.01, 0.52, "small"),
        (-0.02, 0.02, -0.01, 0.52, "against"),
        (-0.02, 0.05, 0.01, 0.52, "unclear"),
        (0.01, 0.06, -0.01, 0.52, "unclear"),
    ],
)
def test_verdict_follows_the_written_table(low, high, smallest, patients_high, expected):
    main = {"ci_low": low, "ci_high": high, "min_model": smallest}
    assert verdict(main, {"ci_high": patients_high}) == expected


def test_ages():
    assert age_in_years("003Y") == 3 and age_in_years("006M") == 0.5
    assert np.isnan(age_in_years("")) and np.isnan(age_in_years("old"))


def test_analysis_runs_end_to_end_and_saves_no_image_rows():
    labels, readers, scores = made_up(dict.fromkeys("ABCDEF", 1.0), count=1500)
    rng = np.random.default_rng(1)
    pool = pd.DataFrame(
        {
            "primary": labels.astype(float),
            "reader": readers,
            "dense": labels & (rng.random(1500) < 0.4),
            "age": np.where(rng.random(1500) < 0.05, np.nan, rng.uniform(0, 8, 1500)),
        }
    )
    both = {reader_test.SECOND: scores, reader_test.MAIN: scores}
    compared, totals, answer = reader_test.analyse(pool, both, readers, scores)
    assert len(compared) == 5 and len(totals) == 22
    assert answer in {"for", "mixed", "small", "against", "unclear"}


def test_runs_only_once(monkeypatch, tmp_path):
    monkeypatch.setattr(reader_test, "RESULTS", tmp_path)
    (tmp_path / "readers").mkdir()
    (tmp_path / "readers" / "comparisons.csv").touch()
    with pytest.raises(SystemExit, match="only once"):
        reader_test.main()
