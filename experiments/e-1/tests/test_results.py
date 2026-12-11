"""Structural JSON result writer: validation, canonical bytes, atomic
writes, re-read validation and proven refusals."""

import json
from pathlib import Path

import pytest

from e1_ml.results import (
    SCHEMA_NAME,
    ResultValidationError,
    assert_refusals,
    canonical_bytes,
    minimal_doc,
    validate,
    write_results,
)


def valid_doc():
    doc = minimal_doc()
    doc["arms"]["random/random"].update({
        "best_exact_size": 39700,
        "best_proxy": -300,
        "proxy_candidates": 100,
        "finalists": 8,
        "eval_seeds": [101],
        "delta_vs_floor": 65,
    })
    doc["scorer"] = {
        "mode": "rust",
        "exact": True,
        "binary": "/path/to/e-1",
        "floor_size": 39765,
    }
    return doc


class TestValidation:
    def test_minimal_doc_is_valid(self):
        validate(minimal_doc())

    def test_valid_doc_passes(self):
        validate(valid_doc())

    def test_wrong_schema_refused(self):
        doc = valid_doc()
        doc["schema"] = "other-v1"
        with pytest.raises(ResultValidationError, match="schema"):
            validate(doc)

    def test_missing_arm_refused(self):
        doc = valid_doc()
        del doc["arms"]["learned/learned"]
        with pytest.raises(ResultValidationError, match="four ablations"):
            validate(doc)

    def test_extra_arm_refused(self):
        doc = valid_doc()
        doc["arms"]["bonus"] = doc["arms"]["random/random"]
        with pytest.raises(ResultValidationError, match="four ablations"):
            validate(doc)

    def test_missing_arm_key_refused(self):
        doc = valid_doc()
        del doc["arms"]["random/random"]["best_exact_size"]
        with pytest.raises(ResultValidationError, match="best_exact_size"):
            validate(doc)

    def test_wrong_type_refused(self):
        doc = valid_doc()
        doc["arms"]["random/random"]["best_exact_size"] = "39700"
        with pytest.raises(ResultValidationError, match="int"):
            validate(doc)

    def test_bool_counting_as_int_refused(self):
        doc = valid_doc()
        doc["dataset"]["states"] = True
        with pytest.raises(ResultValidationError, match="int"):
            validate(doc)

    def test_probability_out_of_range_refused(self):
        doc = valid_doc()
        doc["arms"]["random/random"]["noise_mean_flip_prob"] = 1.5
        with pytest.raises(ResultValidationError, match=r"\[0,1\]"):
            validate(doc)

    def test_nan_refused(self):
        doc = valid_doc()
        doc["wall_seconds"] = float("nan")
        with pytest.raises(ResultValidationError, match="finite"):
            validate(doc)

    def test_missing_nested_field_refused(self):
        doc = valid_doc()
        del doc["collapse_check"]["verdict"]
        with pytest.raises(ResultValidationError, match="collapse_check.verdict"):
            validate(doc)

    def test_negative_exact_size_refused(self):
        doc = valid_doc()
        doc["arms"]["random/random"]["best_exact_size"] = -1
        with pytest.raises(ResultValidationError, match=">= 0"):
            validate(doc)


class TestCanonicalBytes:
    def test_sorted_tight_deterministic(self):
        a = canonical_bytes(valid_doc())
        b = canonical_bytes(valid_doc())
        assert a == b
        assert a.endswith(b"\n")
        assert b",\"" in a  # tight separators (no spaces)
        # key order is sorted regardless of insertion order
        shuffled = json.loads(a.decode())
        assert canonical_bytes(shuffled) == a

    def test_allow_nan_refused_at_serialization(self):
        doc = valid_doc()
        doc["training"]["seconds"] = float("inf")
        with pytest.raises(ValueError, match="Out of range|inf"):
            canonical_bytes(doc)


class TestWriteResults:
    def test_atomic_write_and_reread(self, tmp_path: Path):
        p = tmp_path / "results.json"
        data = write_results(p, valid_doc())
        on_disk = p.read_bytes()
        assert on_disk == data
        assert json.loads(on_disk.decode()) == valid_doc()
        assert not list(tmp_path.glob("*.tmp"))

    def test_refuses_to_write_invalid_doc(self, tmp_path: Path):
        p = tmp_path / "bad.json"
        doc = valid_doc()
        doc["arms"].pop("random/learned")
        with pytest.raises(ResultValidationError):
            write_results(p, doc)
        assert not p.exists()  # nothing left behind

    def test_refusal_suite_passes(self):
        assert_refusals()

    def test_schema_name_is_versioned(self):
        assert SCHEMA_NAME == "e1-ml-results-v1"
