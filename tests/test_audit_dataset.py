import numpy as np
import pandas as pd
from PIL import Image

from data.scripts.audit_dataset import (
    difference_hash,
    group_overlap,
    label_mismatches,
    near_duplicate_pairs,
    patient_key,
    subtype_from_name,
)


def test_subtype_and_patient_key_come_from_the_file_name():
    assert subtype_from_name("train_1_person1006_bacteria_2937.jpeg") == "bacteria"
    assert subtype_from_name("test_1_person10_virus_35.jpeg") == "virus"
    assert subtype_from_name("test_0_NORMAL2-IM-0123-0001.jpeg") == "normal"
    assert patient_key("train_1_person1006_bacteria_2937.jpeg") == "person1006"
    assert patient_key("test_0_NORMAL2-IM-0123-0001.jpeg") == "NORMAL2-IM-0123"
    assert patient_key("train_0_IM-0115-0001.jpeg") == "IM-0115"
    assert patient_key("scan.png") is None


def test_label_mismatch_is_flagged():
    frame = pd.DataFrame({"subtype": ["bacteria", "normal", "virus", "unknown"], "label": [1, 0, 0, 1]})
    assert label_mismatches(frame).index.tolist() == [2, 3]


def test_group_overlap_counts_only_keys_in_several_splits():
    frame = pd.DataFrame(
        {
            "label": [0, 0, 0, 1],
            "patient_key": ["IM-1", "IM-1", "IM-2", "IM-1"],
            "split": ["train", "test", "test", "val"],
        }
    )
    result = group_overlap(frame, 0)
    assert result["keys_in_several_splits"] == 1
    assert result["images_affected"] == 2
    assert result["test_images_affected"] == 1


def test_near_duplicates_survive_resizing_but_different_images_do_not_match():
    rng = np.random.default_rng(0)
    coarse = Image.fromarray(rng.integers(0, 255, (12, 12), dtype=np.uint8))
    other = Image.fromarray(rng.integers(0, 255, (12, 12), dtype=np.uint8))
    original = coarse.resize((400, 300), Image.Resampling.BICUBIC)
    a = difference_hash(original)[None]
    b = np.stack([difference_hash(original.resize((200, 150))), difference_hash(other.resize((400, 300)))])
    assert [pair[:2] for pair in near_duplicate_pairs(a, b, 16)] == [(0, 0)]
