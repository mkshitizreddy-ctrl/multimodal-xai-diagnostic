import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import torchxrayvision as xrv
import yaml
from PIL import Image

from src.outside import start_test
from src.outside.limit_test import adapt_first_layer
from src.outside.start_test import FIXED, HOME, PLAIN, ChestModelAlone, analyse, checkpoint, verdict


def test_training_script_starts_from_the_given_weights(tmp_path):
    """Runs src/train.py for one epoch on noise, with a learning rate of zero."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(4):
        Image.fromarray(rng.integers(0, 256, (40, 40), dtype=np.uint8)).save(tmp_path / f"{i}.png")
        rows.append((f"{i}.png", i % 2, 4.0, "Male", 37.0, 98.0))
    columns = ["Image Index", "Pneumonia", "Patient Age", "Patient Gender", "Temperature", "SpO2"]
    pd.DataFrame(rows, columns=columns).to_csv(tmp_path / "rows.csv", index=False)
    with open(start_test.CONFIG, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    config["data"].update(image_dir=str(tmp_path), image_size=64)
    config["data"].update(train_csv=str(tmp_path / "rows.csv"), val_csv=str(tmp_path / "rows.csv"))
    config["model"]["pretrained"] = False
    config["train"].update(epochs=1, num_workers=0, batch_size=4, lr=0.0)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    weights = adapt_first_layer(xrv.models.DenseNet(weights=None).features.state_dict())
    torch.save(weights, tmp_path / "start.pth")

    command = [sys.executable, "src/train.py", "--train-config", str(tmp_path / "config.yaml")]
    command += ["--checkpoint-dir", str(tmp_path / "out"), "--log-dir", str(tmp_path / "log")]
    subprocess.run([*command, "--backbone-weights", str(tmp_path / "start.pth")], check=True)
    saved = torch.load(tmp_path / "out" / "best_model.pth", map_location="cpu", weights_only=False)
    for name in ("conv0.weight", "denseblock4.denselayer16.conv2.weight"):
        torch.testing.assert_close(saved["model_state_dict"][f"features.{name}"], weights[name])


def test_chest_model_alone_gets_the_input_it_expects():
    library = xrv.models.DenseNet(weights=None).eval()
    library.pathologies = xrv.models.model_urls[start_test.CHEST_WEIGHTS]["labels"]
    grey = torch.rand(2, 1, 64, 64)
    with torch.no_grad():
        expected = library((2 * grey - 1) * 1024)[:, list(library.pathologies).index("Pneumonia")]
        found = ChestModelAlone(library).eval()(((grey - 0.5) / 0.25).expand(-1, 3, -1, -1))
    torch.testing.assert_close(found, expected, rtol=1e-3, atol=1e-3)


def test_only_the_three_old_models_are_reused():
    folders = {checkpoint(start, seed).parent for start in start_test.STARTS for seed in start_test.ALL_SEEDS}
    assert len(folders) == 12
    assert sum(folder.parent == start_test.FOLDER for folder in folders) == 9


@pytest.mark.parametrize(
    "low, high, improved, expected",
    [
        (0.005, 0.04, 5, "better"),
        (0.005, 0.015, 6, "better, but small"),
        (0.005, 0.04, 4, "unclear"),
        (-0.02, 0.015, 3, "no useful gain"),
        (-0.02, 0.04, 5, "unclear"),
    ],
)
def test_verdict_follows_the_written_table(low, high, improved, expected):
    assert verdict({"ci_low": low, "ci_high": high, "pairs_improved": improved}) == expected


@pytest.mark.parametrize("home, passes", [(3.0, True), (2.0, False)])
def test_analysis_finds_the_built_in_answer(home, passes):
    rng, count = np.random.default_rng(0), 1500
    y = rng.random(count) < 0.3

    def scores(distance):
        return y * distance + rng.normal(size=(6, count))

    labels = {PLAIN: y, FIXED: y, HOME: y}
    given = {
        PLAIN: {"imagenet": scores(0.5), "chest": scores(1.0)},
        FIXED: {"imagenet": scores(1.0), "chest": scores(1.0)},
        HOME: {"imagenet": scores(3.0), "chest": scores(home)},
    }
    compared, totals, answers = analyse(labels, given, {name: scores(1.0)[0] for name in labels}, 100)
    assert answers == {"main": "better", "safety_check_at_home_passes": passes}
    assert len(compared) == 3 and len(totals) == 9


def test_results_are_computed_only_once(monkeypatch, tmp_path):
    monkeypatch.setattr(start_test, "RESULTS", tmp_path)
    (tmp_path / "start").mkdir()
    (tmp_path / "start" / "comparisons.csv").touch()
    with pytest.raises(SystemExit, match="only once"):
        start_test.main()
