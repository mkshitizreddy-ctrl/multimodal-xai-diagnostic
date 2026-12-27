from scripts.run_pipeline import ROOT, STEPS, audit_problems

CLEAN = {
    "label_mismatches": 0,
    "exact_duplicate_images": 0,
    "pneumonia_patients": {"keys_in_several_splits": 0},
    "test_split_matches_published_results": True,
}


def test_every_step_points_to_a_real_script():
    assert all((ROOT / script).is_file() for _title, script, _output in STEPS)


def test_training_is_blocked_only_by_real_problems():
    assert audit_problems(CLEAN) == []
    assert len(audit_problems({**CLEAN, "label_mismatches": 3})) == 1
    assert len(audit_problems({**CLEAN, "test_split_matches_published_results": None})) == 1
