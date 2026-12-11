"""v2 results schema tests (validated writer, version handling)."""

import json
from pathlib import Path

import pytest

from e1_ml.results import (
    SCHEMA_V1,
    SCHEMA_V2,
    ResultValidationError,
    assert_refusals,
    canonical_bytes,
    minimal_doc,
    minimal_v2_doc,
    validate,
    write_results,
)


def valid_v2_doc():
    doc = minimal_v2_doc()
    doc["arms"]["learned/learned"].update({
        "best_exact_size": 41000,
        "best_nonfloor_exact_size": -1,
        "best_proxy": 40,
        "proxy_candidates": 900,
        "finalists": 16,
        "eval_seeds": [101, 202, 303],
        "delta_vs_floor": -1235,
    })
    doc["scorer"] = {
        "mode": "rust",
        "exact": True,
        "binary": "target/release/e-1",
        "floor_size": 39765,
    }
    doc["v2"]["exact_transitions"] = {
        "scored": 96,
        "train": 64,
        "validation": 32,
        "train_improved": 6,
        "validation_improved": 3,
        "exact": True,
        "seconds": 4.2,
        "mean_p_improved": 0.031,
        "mean_p_degraded": 0.028,
    }
    doc["v2"]["collapse"]["within_state_sample_jaccard"] = 0.12
    doc["v2"]["collapse"]["samples_per_state"] = 4
    return doc


class TestV2Schema:
    def test_minimal_v2_valid(self):
        validate(minimal_v2_doc())

    def test_valid_v2_passes(self):
        validate(valid_v2_doc())

    def test_v1_doc_still_valid(self):
        validate(minimal_doc())

    def test_v2_requires_v2_section(self):
        doc = valid_v2_doc()
        del doc["v2"]
        with pytest.raises(ResultValidationError, match="v2.arch"):
            validate(doc)

    def test_v2_arch_literal(self):
        doc = valid_v2_doc()
        doc["v2"]["arch"] = "v3"
        with pytest.raises(ResultValidationError, match="'v2'"):
            validate(doc)

    def test_v2_exact_transitions_types(self):
        doc = valid_v2_doc()
        doc["v2"]["exact_transitions"]["scored"] = "96"
        with pytest.raises(ResultValidationError, match="int"):
            validate(doc)

    def test_unknown_schema_refused(self):
        doc = valid_v2_doc()
        doc["schema"] = "e1-ml-results-v9"
        with pytest.raises(ResultValidationError, match="schema must be"):
            validate(doc)

    def test_refusal_suite_covers_v2(self):
        assert_refusals()  # includes the v2 refusal cases


class TestV2Write:
    def test_write_and_reread(self, tmp_path: Path):
        p = tmp_path / "results-v2.json"
        data = write_results(p, valid_v2_doc())
        assert json.loads(p.read_bytes().decode()) == valid_v2_doc()
        assert data == canonical_bytes(valid_v2_doc())

    def test_refusal_leaves_no_file(self, tmp_path: Path):
        p = tmp_path / "bad-v2.json"
        doc = valid_v2_doc()
        doc["v2"].pop("collapse")
        with pytest.raises(ResultValidationError):
            write_results(p, doc)
        assert not p.exists()

    def test_schema_names(self):
        assert SCHEMA_V1 == "e1-ml-results-v1"
        assert SCHEMA_V2 == "e1-ml-results-v2"
