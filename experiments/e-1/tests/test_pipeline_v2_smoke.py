"""v2 pipeline smoke test (fake scorer, synthetic font, CPU, small budget).

LONG_TEST: the whole v2 cycle runs; measured budget documented below.
"""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from e1_ml.pipeline import run_pipeline
from e1_ml.results import SCHEMA_V1, SCHEMA_V2, validate


def synthetic_font(n=48, seed=4):
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 256, size=(n, 8)).astype(np.uint8)
    g[g == 0] = 0x18
    shared = np.array([0b11110000, 0b10010000, 0b10010000, 0b11110000], np.uint8)
    g[:, :4] = shared
    return g


@pytest.fixture(scope="module")
def smoke_font(tmp_path_factory):
    from e1_ml.blobfont import fnv1a32

    p = tmp_path_factory.mktemp("font-v2") / "raw.bin"
    g = synthetic_font()
    payload = len(g).to_bytes(4, "little") + g.tobytes()
    p.write_bytes(
        b"E1GF" + bytes([0, 1]) + len(payload).to_bytes(4, "little")
        + payload + fnv1a32(payload).to_bytes(4, "little")
    )
    return p


@pytest.mark.LONG_TEST
def test_v2_pipeline_smoke_with_fake_scorer(smoke_font, tmp_path):
    # Measured budget: ~15-20 s CPU (v2 nets, 20+20 training steps,
    # 3 arms*seeds exact-scoring through the file-exercising fake).
    doc = run_pipeline(
        raw_bin=smoke_font,
        out_dir=tmp_path / "out",
        scorer_mode="fake",
        device="cpu",
        seed=7,
        budget="smoke",
        arch="v2",
        quiet=True,
    )
    validate(doc)
    assert doc["schema"] == SCHEMA_V2
    assert doc["v2"]["arch"] == "v2"
    assert doc["v2"]["mixture_components"] >= 2
    assert doc["v2"]["exact_transitions"]["scored"] > 0
    # train/validation split is disjoint and bounded
    assert doc["v2"]["exact_transitions"]["train"] > 0
    assert doc["v2"]["exact_transitions"]["validation"] > 0
    assert (
        doc["v2"]["exact_transitions"]["train"]
        + doc["v2"]["exact_transitions"]["validation"]
        <= doc["v2"]["exact_transitions"]["scored"]
    )
    for arm in ("random/random", "learned/random", "random/learned",
                "learned/learned"):
        assert arm in doc["arms"]
    assert doc["arms"]["learned/learned"]["best_exact_size"] > 0
    # v2 artifacts are separate from v1
    assert (tmp_path / "out" / "results-v2.json").exists()
    assert (tmp_path / "out" / "weights" / "init-v2.safetensors").exists()
    assert (tmp_path / "out" / "weights" / "noise-v2.safetensors").exists()
    # canonical bytes on disk
    data = (tmp_path / "out" / "results-v2.json").read_bytes()
    assert json.dumps(doc, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode() + b"\n" == data


def test_v1_pipeline_untouched_by_v2(smoke_font, tmp_path):
    """arch=v1 still writes results.json with schema v1 (no v2 section)."""
    doc = run_pipeline(
        raw_bin=smoke_font,
        out_dir=tmp_path / "out",
        scorer_mode="fake",
        device="cpu",
        seed=7,
        budget="smoke",
        arch="v1",
        quiet=True,
    )
    assert doc["schema"] == SCHEMA_V1
    assert "v2" not in doc
    assert (tmp_path / "out" / "results.json").exists()
    assert not (tmp_path / "out" / "results-v2.json").exists()
