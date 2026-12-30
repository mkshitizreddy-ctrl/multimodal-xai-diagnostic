import numpy as np
import pytest

from src.outside import local_age_test, reader_test
from src.outside.local_age_test import age_groups, analyse, divide, verdict


def test_age_groups():
    ages = age_groups(np.array([0.5, 1.0, 5.9, 6.0, np.nan]))
    assert ages.tolist() == ["baby", "child", "child", "older", "unknown"]


def test_parts_are_balanced_repeatable_and_keep_look_alikes_together():
    keys = np.repeat(["a", "b", "c"], [500, 103, 7])
    parts = divide(keys, [], 0)
    np.testing.assert_array_equal(parts, divide(keys, [], 0))
    assert (parts != divide(keys, [], 1)).any()
    assert np.ptp(np.bincount(parts)) <= 1
    assert np.ptp(np.bincount(parts[keys == "b"])) <= 1
    pairs = [(0, 1), (1, 2), (3, 600)]
    joined = divide(keys, pairs, 0)
    assert joined[0] == joined[1] == joined[2] and joined[3] == joined[600]


def result(low, smallest=0.01):
    return {"ci_low": low, "min_model": smallest}


@pytest.mark.parametrize(
    "more_gain, baby_gain, harder, expected",
    [
        (result(0.01), result(0.01), result(-0.01), "lacked babies"),
        (result(0.01), result(0.01), result(0.01), "both"),
        (result(0.01), result(-0.01), result(0.01), "babies harder"),
        (result(0.01, -0.01), result(0.01), result(-0.01), "unclear"),
        (result(-0.01), result(0.01), result(0.01, -0.01), "unclear"),
    ],
)
def test_verdict_follows_the_written_table(more_gain, baby_gain, harder, expected):
    assert verdict(more_gain, baby_gain, harder) == expected


def made_up(local_baby, local_child, source_baby, source_child, count=3000):
    """Scores whose distance between the classes is set for each age group."""
    rng = np.random.default_rng(0)
    labels, ages = rng.random(count) < 0.3, rng.choice(["baby", "child"], count)
    parts = np.stack([rng.integers(0, 5, count) for _ in range(3)])
    baby = ages == "baby"
    # A different offset per part, as separate models have: pairs across parts must not count.
    local = [rng.normal(size=count) + labels * np.where(baby, local_baby, local_child) + 9 * p for p in parts]
    source = [rng.normal(size=count) + labels * np.where(baby, source_baby, source_child) for _ in parts]
    readers = rng.choice(list("ABC"), count)
    return labels, readers, ages, parts, np.stack(local), np.stack(source)


@pytest.mark.parametrize(
    "distances, expected",
    [((1.5, 1.5, 0.3, 1.5), "lacked babies"), ((0.3, 1.5, 0.3, 1.5), "babies harder")],
)
def test_analysis_finds_the_built_in_answer(monkeypatch, distances, expected):
    monkeypatch.setattr(reader_test.bootstrap, "__defaults__", (60, 0))
    compared, totals, answer = analyse(*made_up(*distances))
    assert answer == expected
    assert len(compared) == 7 and len(totals) == 6
    assert totals["auroc_mean"].between(0.5, 0.95).all()


def test_results_are_computed_only_once(monkeypatch, tmp_path):
    monkeypatch.setattr(local_age_test, "RESULTS", tmp_path)
    (tmp_path / "babies").mkdir()
    (tmp_path / "babies" / "comparisons.csv").touch()
    with pytest.raises(SystemExit, match="only once"):
        local_age_test.main()
