"""Scorer contract tests.

The real ``e-1 --ml-score`` binary is exercised by the separate integration
run; these tests use a tiny fake CLI that implements the same MLA1/MLS1
contract to prove the subprocess plumbing (temp files, argv, parsing,
count validation) and the FakeScorer's file-exercise path.
"""

import numpy as np
import pytest

from e1_ml.mlformat import AtlasBatch, ScoreResponse
from e1_ml.scorer import (
    FakeCliScript,
    FakeScorer,
    RustScorer,
    probe_binary,
)
from e1_ml.blobfont import byte_demand_table


@pytest.fixture
def fake_cli(tmp_path):
    script = FakeCliScript(tmp_path)
    return script.scorer()


class TestRustScorerContractViaFakeCli:
    def test_scores_in_input_order(self, fake_cli):
        rows = np.array([[0], [1], [2]], dtype=np.uint64)
        result = fake_cli.score(rows, width=64, height=1)
        assert result.exact is True  # plumbing identical to the real CLI
        assert result.floor_size == 40000 - 64 - 1
        assert result.sizes.tolist() == [1000, 1001, 1002]  # input order

    def test_batch_stays_one_invocation(self, fake_cli):
        rows = np.zeros((50, 8), np.uint64)
        result = fake_cli.score(rows, width=64, height=8)
        assert len(result.sizes) == 50

    def test_empty_batch(self, fake_cli):
        result = fake_cli.score(np.zeros((0, 8), np.uint64), width=64, height=8)
        assert len(result.sizes) == 0
        assert result.floor_size == 40000 - 64 - 8


class TestRustScorerRefusals:
    def test_missing_binary_raises_cleanly(self):
        scorer = RustScorer("/nonexistent/e-1-binary")
        with pytest.raises(RuntimeError):
            scorer.score(np.zeros((1, 8), np.uint64), 64, 8)

    def test_probe_rejects_broken_binary(self, tmp_path):
        broken = tmp_path / "broken-e-1"
        broken.write_text("#!/usr/bin/env python3\nraise SystemExit(2)\n")
        broken.chmod(0o755)
        assert probe_binary(broken) is False


class TestFakeScorer:
    def glyphs(self):
        rng = np.random.default_rng(1)
        return rng.integers(0, 256, size=(16, 8)).astype(np.uint8)

    def test_deterministic_sizes(self):
        g = self.glyphs()
        f1 = FakeScorer(g)
        f2 = FakeScorer(g)
        rows = np.array([[1, 0, 0]], np.uint64)
        r1 = f1.score(rows, 64, 3)
        r2 = f2.score(rows, 64, 3)
        assert np.array_equal(r1.sizes, r2.sizes)
        assert r1.exact is False  # never claim exactness from the fake
        assert r1.source == "fake"

    def test_exercises_file_contract(self):
        g = self.glyphs()
        # The fake writes MLA1/MLS1 through the real writers and re-reads
        # them; a contract violation would raise FormatError.
        scorer = FakeScorer(g)
        rows = np.zeros((3, 8), np.uint64)
        result = scorer.score(rows, 64, 8)
        assert result.floor_size > 0

    def test_sizes_within_u32(self):
        g = self.glyphs()
        scorer = FakeScorer(g)
        rows = np.random.default_rng(2).integers(
            0, 2**32, size=(5, 64)
        ).astype(np.uint64)
        result = scorer.score(rows, 64, 64)
        assert result.sizes.min() >= 0 and result.sizes.max() < 2**32

    def test_demand_table_shared_with_proxy(self):
        g = self.glyphs()
        scorer = FakeScorer(g)
        assert np.array_equal(scorer.demand, byte_demand_table(g))


class TestResponseParsing:
    def test_response_dataclass_roundtrip(self):
        r = ScoreResponse(floor_size=7, sizes=(1, 2, 3))
        assert ScoreResponse.from_bytes(r.to_bytes()) == r
        b = AtlasBatch(width=8, height=1, rows=np.array([[255]], np.uint64))
        assert AtlasBatch.from_bytes(b.to_bytes()) == b
