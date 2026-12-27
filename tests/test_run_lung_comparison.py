from pathlib import Path

from scripts.run_lung_comparison import CONFIGS, DONE_FILE, SEEDS, plan_runs
from src.explain.lung_aware_eval import GROUPS as LUNG_GROUPS
from src.explain.outline_control_eval import GROUPS as OUTLINE_GROUPS


def test_checkpoint_folders_match_what_the_evaluation_scripts_expect():
    planned = {run["checkpoint_dir"].as_posix() for run in plan_runs(CONFIGS, SEEDS, Path("checkpoints"))}
    expected = {
        Path(folder(seed)).as_posix()
        for groups in (LUNG_GROUPS, OUTLINE_GROUPS)
        for folder in groups.values()
        for seed in SEEDS
    }
    assert planned == expected
    assert all(Path(config).is_file() for config in CONFIGS.values())


def test_only_completed_runs_are_skipped(tmp_path):
    finished, interrupted = plan_runs(["baseline", "fixed_box"], [42], tmp_path)
    finished["checkpoint_dir"].mkdir()
    (finished["checkpoint_dir"] / DONE_FILE).write_text("{}")
    interrupted["checkpoint_dir"].mkdir()
    (interrupted["checkpoint_dir"] / "best_model.pth").touch()
    assert [run["done"] for run in plan_runs(["baseline", "fixed_box"], [42], tmp_path)] == [True, False]
