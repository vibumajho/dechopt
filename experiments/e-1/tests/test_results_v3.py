"""v3 results schema tests (validated writer, version handling)."""

from pathlib import Path

import pytest

from e1_ml.results import (
    SCHEMA_V3,
    ResultValidationError,
    assert_refusals,
    canonical_bytes,
    minimal_v3_doc,
    validate,
    write_results,
)


def valid_v3_doc():
    doc = minimal_v3_doc()
    for arm in doc["arms"].values():
        arm.update({
            "best_exact_size": 39765,
            "best_nonfloor_exact_size": -1,
            "best_proxy": 0,
            "proxy_candidates": 900,
            "finalists": 0,
            "eval_seeds": [101, 202, 303],
            "delta_vs_floor": 0,
            "stop_rate": 0.1,
            "budget_histogram": [3, 2, 4, 1, 2, 1, 0, 0, 0],
            "flips_per_action": 16.0,
            "unique_states": 400,
            "exact_evaluations": 144,
        })
    doc["scorer"] = {
        "mode": "rust",
        "exact": True,
        "binary": "target/release/e-1",
        "floor_size": 39765,
    }
    doc["v3"]["corpus"] = {
        "parents": 1024,
        "candidates": 4096,
        "scored": 5120,
        "exact": True,
        "seconds": 120.0,
        "train_pairs": 2870,
        "validation_pairs": 610,
        "test_pairs": 616,
        "train_positive": 40,
        "validation_positive": 8,
        "test_positive": 9,
        "train_negative": 2600,
        "validation_negative": 550,
        "test_negative": 560,
        "train_neutral": 230,
        "validation_neutral": 52,
        "test_neutral": 47,
    }
    doc["v3"]["critic"] = {
        "validation_spearman": 0.42,
        "validation_pairwise_accuracy": 0.61,
        "test_spearman": 0.38,
        "test_pairwise_accuracy": 0.59,
    }
    doc["v3"]["winner_verified"] = True
    return doc


class TestV3Schema:
    def test_minimal_v3_valid(self):
        validate(minimal_v3_doc())

    def test_valid_v3_passes(self):
        validate(valid_v3_doc())

    def test_missing_v3_section_refused(self):
        doc = valid_v3_doc()
        del doc["v3"]
        with pytest.raises(ResultValidationError, match="v3.arch"):
            validate(doc)

    def test_v3_arch_literal(self):
        doc = valid_v3_doc()
        doc["v3"]["arch"] = "v1"
        with pytest.raises(ResultValidationError, match="'v3'"):
            validate(doc)

    def test_v3_requires_actor_not_noise(self):
        doc = valid_v3_doc()
        doc["models"]["noise"] = {"params": 0, "safetensors_bytes": 0, "path": ""}
        validate(doc)  # extra keys beyond the required set are tolerated
        del doc["models"]["actor"]
        with pytest.raises(ResultValidationError, match="models.actor.params"):
            validate(doc)

    def test_arm_needs_v3_keys(self):
        doc = valid_v3_doc()
        doc["arms"]["random/random"].pop("stop_rate")
        with pytest.raises(ResultValidationError, match="stop_rate"):
            validate(doc)

    def test_stop_rate_in_unit_interval(self):
        doc = valid_v3_doc()
        doc["arms"]["random/random"]["stop_rate"] = 1.5
        with pytest.raises(ResultValidationError, match=r"\[0,1\]"):
            validate(doc)

    def test_budget_histogram_must_be_list(self):
        doc = valid_v3_doc()
        doc["arms"]["random/random"]["budget_histogram"] = "k1"
        with pytest.raises(ResultValidationError, match="list"):
            validate(doc)

    def test_refusal_suite_covers_v3(self):
        assert_refusals()


class TestV3Write:
    def test_write_and_reread(self, tmp_path: Path):
        p = tmp_path / "results-v3.json"
        data = write_results(p, valid_v3_doc())
        assert p.read_bytes() == data
        assert data == canonical_bytes(valid_v3_doc())

    def test_refusal_leaves_no_file(self, tmp_path: Path):
        p = tmp_path / "bad-v3.json"
        doc = valid_v3_doc()
        doc["v3"].pop("critic")
        with pytest.raises(ResultValidationError):
            write_results(p, doc)
        assert not p.exists()
