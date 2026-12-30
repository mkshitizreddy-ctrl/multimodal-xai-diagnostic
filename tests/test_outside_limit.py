import hashlib

import numpy as np
import pytest
import torch
import torchxrayvision as xrv
from torch import nn

from src.outside import limit_test, reader_test
from src.outside.limit_test import adapt_first_layer, analyse, fit, new_model, verdict


def test_chest_start_gives_the_same_features_as_the_library():
    torch.manual_seed(0)
    library = xrv.models.DenseNet(weights=None).eval()
    with torch.no_grad():  # realistic statistics for an input in [-1024, 1024]
        library.features.norm0.running_var.fill_(300.0**2)
        library.features.norm0.running_mean.fill_(20.0)
    ours = new_model("chest_start", adapt_first_layer(library.features.state_dict())).eval()
    grey = torch.rand(2, 1, 64, 64)
    with torch.no_grad():
        expected = library.features((2 * grey - 1) * 1024)
        found = ours.features(((grey - 0.5) / 0.25).expand(-1, 3, -1, -1))
    torch.testing.assert_close(found, expected, rtol=1e-3, atol=1e-3)


def test_chest_file_is_loaded_only_if_it_is_the_published_one(monkeypatch, tmp_path):
    library = xrv.models.DenseNet(weights=None)
    url = xrv.models.model_urls[limit_test.CHEST_WEIGHTS]["weights_url"]
    path = tmp_path / url.rsplit("/", 1)[1]
    torch.save(library, path)
    monkeypatch.setattr(xrv.utils, "get_cache_dir", lambda: str(tmp_path))
    with pytest.raises(SystemExit, match="not the published"):
        limit_test.chest_features()
    monkeypatch.setattr(limit_test, "CHEST_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    found = limit_test.chest_features()
    torch.testing.assert_close(found["conv0.weight"], library.features.conv0.weight.detach())


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(1, 1)

    def forward(self, x):
        return self.layer(x.mean(dim=(1, 2, 3))[:, None])


@pytest.mark.parametrize("mixed", [False, True])
def test_fit_learns_an_easy_task(mixed):
    labels = np.arange(64) % 2 == 0
    images = np.where(labels[:, None, None], 255, 0).astype(np.uint8) * np.ones((1, 16, 16), dtype=np.uint8)
    model = Tiny()
    nn.init.constant_(model.layer.weight, 0.1)
    before = model.layer.weight.item()
    fit(model, images, labels, 0, mixed, steps=20)
    assert model.layer.weight.item() > before


@pytest.mark.parametrize(
    "low, high, smallest, expected",
    [
        (0.005, 0.04, 0.01, "better"),
        (0.005, 0.015, 0.01, "better, but small"),
        (-0.02, 0.015, 0.01, "no useful gain"),
        (-0.02, 0.04, 0.01, "unclear"),
        (0.005, 0.04, -0.01, "unclear"),
    ],
)
def test_verdict_follows_the_written_table(low, high, smallest, expected):
    assert verdict({"ci_low": low, "ci_high": high, "min_model": smallest}) == expected


def test_analysis_finds_the_built_in_answer(monkeypatch):
    monkeypatch.setattr(reader_test.bootstrap, "__defaults__", (60, 0))
    rng, count = np.random.default_rng(0), 3000
    labels, ages = rng.random(count) < 0.3, rng.choice(["baby", "child"], count)
    parts = np.stack([rng.integers(0, 5, count) for _ in range(3)])
    noise = rng.normal(size=count)

    def scores(distance):
        return np.stack([labels * distance + noise + 0.2 * rng.normal(size=count) + 9 * p for p in parts])

    given = {"control": scores(1.0), "chest_start": scores(1.0), "large_images": scores(1.6)}
    readers = rng.choice(list("ABC"), count)
    compared, totals, answers = analyse(labels, readers, ages, labels & (noise > 0), parts, given)
    assert answers == {"chest_start": "no useful gain", "large_images": "better"}
    assert len(compared) == 6 and len(totals) == 18


def test_results_are_computed_only_once(monkeypatch, tmp_path):
    monkeypatch.setattr(limit_test, "RESULTS", tmp_path)
    (tmp_path / "limit").mkdir()
    (tmp_path / "limit" / "comparisons.csv").touch()
    with pytest.raises(SystemExit, match="only once"):
        limit_test.main()
