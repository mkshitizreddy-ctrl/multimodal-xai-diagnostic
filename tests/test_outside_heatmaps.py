import numpy as np
import pytest
import torch
from torch import nn

from src.outside import heatmaps
from src.outside.heatmaps import agreement, box_mask, compare, peak_inside


def test_box_mask_scales_each_axis_separately():
    mask = box_mask(np.array([[100, 0, 200, 100]]), width=200, height=400, size=8)
    assert mask[:2, 4:].all() and mask.sum() == 8


def test_agreement_and_peak():
    mask = np.zeros((2, 4, 4), dtype=bool)
    mask[:, :2] = True
    maps = np.stack([mask[0].astype(float), np.zeros((4, 4))])
    np.testing.assert_allclose(agreement(maps, mask), [1.0, 0.5])
    np.testing.assert_array_equal(peak_inside(maps, mask), [True, False])


def test_compare_reports_the_difference_and_run_range():
    before = np.random.default_rng(0).random((3, 50))
    result = compare(before + np.array([[0.1], [0.2], [0.3]]), before)
    assert result["difference"] == pytest.approx(0.2)
    assert result["min_run"] == pytest.approx(0.1) and result["max_run"] == pytest.approx(0.3)
    assert result["ci_low"] == pytest.approx(0.2) and result["ci_high"] == pytest.approx(0.2)


class BrightCorner(nn.Module):
    """Its output depends only on the top left corner."""

    def __init__(self):
        super().__init__()
        self.layer = nn.Conv2d(3, 1, 1, bias=False)
        nn.init.ones_(self.layer.weight)

    def get_target_layer(self):
        return self.layer

    def forward(self, x):
        return self.layer(x)[:, :, :16, :16].mean(dim=(2, 3))


@pytest.mark.parametrize("method", heatmaps.METHODS)
def test_heatmaps_find_the_part_the_model_uses(monkeypatch, method):
    monkeypatch.setattr(heatmaps, "device", lambda: torch.device("cpu"))
    images = np.zeros((2, 64, 64), dtype=np.uint8)
    images[:, :16, :16] = 255
    mask = np.zeros((2, 64, 64), dtype=bool)
    mask[:, :16, :16] = True
    maps = heatmaps.heatmaps(BrightCorner(), images, method)
    assert maps.shape == (2, 64, 64)
    assert (agreement(maps, mask) > 0.95).all()


def test_runs_only_after_the_final_test_and_only_once(monkeypatch, tmp_path):
    monkeypatch.setattr(heatmaps, "RESULTS", tmp_path)
    with pytest.raises(SystemExit, match="final_test"):
        heatmaps.main()
    (tmp_path / "heatmaps").mkdir()
    (tmp_path / "heatmaps" / "summary.csv").touch()
    with pytest.raises(SystemExit, match="only once"):
        heatmaps.main()
