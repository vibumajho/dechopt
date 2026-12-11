"""IGNORED PROBE — the real v3 cycle (heavy, never in the default suite).

Run explicitly:

    E1_ML_LONG=1 uv run pytest \
        experiments/e-1/tests/test_probe_v3_cycle.py -q -s

Builds the full exact-scored corpus (1024 parents x 4 candidates + parent
sizes, ~5k exact scores through the release Rust scorer), runs Stage A
pretraining, Stage B active REINFORCE, and the matched-budget four-arm
ablation over three seeds. Writes results and weights under
target/e-1-ml/ only. Measured budget: minutes of wall time dominated by
exact scoring.
"""

import pytest

torch = pytest.importorskip("torch")

from e1_ml.results import SCHEMA_V3, validate


@pytest.mark.LONG_TEST
def test_probe_full_v3_cycle(tmp_path):
    from e1_ml.dataset_v3 import load_corpus
    from e1_ml.scorer import RustScorer
    from e1_ml.train_v3 import run_cycle

    repo = pytest_repo_root()
    raw_bin = repo / "target" / "e-1" / "raw.bin"
    if not raw_bin.exists():
        pytest.skip("target/e-1/raw.bin not built")
    scorer = RustScorer.discover()
    if scorer is None:
        pytest.skip("no working e-1 --ml-score binary")
    out = repo / "target" / "e-1-ml"
    doc = run_cycle(
        raw_bin, out, scorer, seed=20261212, device="auto", quiet=False,
    )
    validate(doc)
    assert doc["schema"] == SCHEMA_V3
    assert doc["scorer"]["exact"] is True
    assert doc["v3"]["corpus"]["candidates"] >= 4096
    assert doc["v3"]["winner_verified"] is True
    # results and weights under target/e-1-ml only
    assert (out / "results-v3.json").exists()
    for name in ("init-v3", "actor-v3", "critic-v3", "font-encoder-v3"):
        assert (out / "weights" / f"{name}.safetensors").exists()
    loaded = load_corpus(out / "corpus-v3")
    assert len(loaded.rows) == doc["v3"]["corpus"]["candidates"]


def pytest_repo_root():
    from pathlib import Path

    return Path(__file__).resolve().parents[3]
