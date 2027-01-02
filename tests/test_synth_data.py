import random

from labels import LABEL2ID, to_bio
from synth_data import HELD_OUT, TAG_NAMES, make_dataset, make_rows, name_pools
from synth_text import generate_invoice


def test_synth_data_names_do_not_overlap():
    train_stems, train_brands = name_pools("train")
    test_stems, test_brands = name_pools("test")
    assert not set(train_stems + train_brands) & set(test_stems + test_brands)
    assert set(test_stems + test_brands) == HELD_OUT
    assert name_pools("val") == name_pools("train")


def test_synth_data_held_out_names_absent_from_train():
    for split in ("train", "val"):
        for words in make_rows(split, 40)["words"]:
            assert not HELD_OUT & set(words)


def test_synth_data_tags_convert_back_to_generator_labels():
    stems, brands = name_pools("train")
    rng = random.Random(1)
    for _ in range(50):
        inv = generate_invoice(rng, stems, brands)
        tags = [0 if lab == "O" else TAG_NAMES.index("S-" + lab[2:]) for lab in inv["labels"]]
        bio = to_bio(TAG_NAMES, tags)
        assert bio == inv["labels"] and all(b in LABEL2ID for b in bio)


def test_synth_data_dataset_has_sroie_columns():
    ds = make_dataset("test", 3)
    assert ds.column_names == ["image", "words", "bboxes", "ner_tags"]
    assert len(ds) == 3 and ds[0]["image"].mode == "RGB"
    assert len(ds[0]["words"]) == len(ds[0]["bboxes"]) == len(ds[0]["ner_tags"])
    assert "image" not in ds.remove_columns("image").column_names