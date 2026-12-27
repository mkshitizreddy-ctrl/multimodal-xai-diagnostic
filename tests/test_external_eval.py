import numpy as np
import pandas as pd
import pytest

from data.scripts.prepare_vindr_pcxr import outcome_columns, to_uint8
from src.explain.external_eval_utils import auroc_fast, paired_bootstrap, sens_spec, youden_threshold


def _labels(rows):
    return pd.DataFrame(rows, columns=["image_id", "No finding", "Pneumonia", "Brocho-pneumonia"])


def test_outcomes_leave_out_other_diseases_except_in_versus_all():
    out = outcome_columns(_labels([("a", 1, 0, 0), ("b", 0, 1, 0), ("c", 0, 0, 1), ("d", 0, 0, 0)]))
    np.testing.assert_array_equal(out["primary"], [0, 1, 1, np.nan])
    np.testing.assert_array_equal(out["pneumonia_only"], [0, 1, np.nan, np.nan])
    np.testing.assert_array_equal(out["versus_all"], [0, 1, 1, 0])


def test_contradictory_labels_are_refused():
    with pytest.raises(ValueError):
        outcome_columns(_labels([("a", 1, 1, 0)]))


def test_monochrome1_is_flipped():
    pixels = np.array([[0, 4095]])
    np.testing.assert_array_equal(to_uint8(pixels, False), [[0, 255]])
    np.testing.assert_array_equal(to_uint8(pixels, True), [[255, 0]])


def test_auroc_counts_ties_as_half():
    labels = np.array([0, 0, 1, 1])
    assert auroc_fast(labels, np.array([0.0, 1.0, 2.0, 3.0])) == 1.0
    assert auroc_fast(labels, np.ones(4)) == 0.5
    assert auroc_fast(labels, np.array([0.0, 1.0, 1.0, 2.0])) == 0.875


def test_youden_threshold_separates_the_classes():
    labels, scores = np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.7, 0.9])
    threshold = youden_threshold(labels, scores)
    assert threshold == 0.7
    assert sens_spec(labels, scores, threshold) == (1.0, 1.0)


def test_paired_bootstrap_sign_and_identity():
    rng = np.random.default_rng(1)
    labels = np.repeat([0, 1], 100)
    good = np.stack([labels + rng.normal(0, 0.3, 200) for _ in range(3)])
    weak = np.stack([labels + rng.normal(0, 3.0, 200) for _ in range(3)])
    better = paired_bootstrap(labels, good, weak, 200)
    assert better["ci_low"] > 0
    assert better["min_seed"] <= better["difference"] <= better["max_seed"]
    same = paired_bootstrap(labels, good, good, 50)
    assert same["difference"] == same["ci_low"] == same["ci_high"] == 0
