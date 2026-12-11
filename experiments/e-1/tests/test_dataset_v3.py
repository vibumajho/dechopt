"""v3 corpus tests: trajectory-split leakage, candidate action mixture,
metadata writer refusals, safetensors roundtrip, sparsity reporting.

The corpus used here is tiny and proxy-scored through the FakeScorer so
the default suite stays fast; the real 4,096-candidate release-scorer
build is an ignored probe (tests/test_probe_v3_cycle.py).
"""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from e1_ml.dataset_v3 import (
    CORPUS_SCHEMA,
    build_corpus,
    corpus_metadata_bytes,
    corpus_split_counts,
    load_corpus,
    nearest_budget_class,
    split_families,
    validate_corpus_metadata,
)
from e1_ml.gen import build_dataset, unpack_bits
from e1_ml.sampling_v3 import BUDGETS
from e1_ml.scorer import FakeScorer


def synthetic_font(n=48, seed=4):
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 256, size=(n, 8)).astype(np.uint8)
    g[g == 0] = 0x18
    shared = np.array([0b11110000, 0b10010000, 0b10010000, 0b11110000], np.uint8)
    g[:, :4] = shared
    return g


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    from e1_ml.blobfont import fnv1a32

    fdir = tmp_path_factory.mktemp("font-v3")
    p = fdir / "raw.bin"
    g = synthetic_font()
    payload = len(g).to_bytes(4, "little") + g.tobytes()
    p.write_bytes(
        b"E1GF" + bytes([0, 1]) + len(payload).to_bytes(4, "little")
        + payload + fnv1a32(payload).to_bytes(4, "little")
    )
    font = np.frombuffer(p.read_bytes()[14:-4], np.uint8).reshape(-1, 8)
    ds = build_dataset(font, width=64, height=64, donor_counts=(4, 16),
                       random_initials=6, shift_initials=3, steps=10, seed=5)
    scorer = FakeScorer(font)
    return build_corpus(
        font, ds, scorer, n_parents=16, candidates_per_parent=4, seed=5,
        out_dir=tmp_path_factory.mktemp("corpus-v3"),
    )


class TestSplits:
    def test_no_trajectory_leakage(self, corpus: "object"):
        # every family lives in exactly one split
        fam_split = {}
        for fam, split in zip(corpus.family_of, corpus.split_of):
            key = int(fam)
            if key in fam_split:
                assert fam_split[key] == int(split)
            fam_split[key] = int(split)

    def test_all_three_splits_present(self, corpus):
        counts = corpus_split_counts(corpus)
        assert set(counts) == {"train", "validation", "test"}
        assert counts["train"]["pairs"] > 0
        assert counts["validation"]["pairs"] > 0
        assert counts["test"]["pairs"] > 0
        ratio = counts["train"]["pairs"] / sum(
            counts[s]["pairs"] for s in counts
        )
        assert 0.4 < ratio < 0.95  # roughly the 70% design split

    def test_split_deterministic(self, corpus):
        fams = corpus.family_of
        a = split_families(fams, seed=5)
        b = split_families(fams, seed=5)
        assert a == b
        c = split_families(fams, seed=6)
        assert a != c


class TestCandidates:
    def test_counts_and_parent_coverage(self, corpus):
        assert len(corpus.rows) == 16 * 4
        assert len(set(corpus.parent_of.tolist())) == 16
        # four candidates per parent across the four action kinds
        for p in range(16):
            kinds = sorted(corpus.action_kind[corpus.parent_of == p].tolist())
            assert kinds == [0, 1, 2, 3]

    def test_masks_are_exact_xors(self, corpus):
        for i in range(len(corpus.rows)):
            parent = corpus.parent_rows[corpus.parent_of[i]]
            assert np.array_equal(
                np.bitwise_xor(parent, corpus.rows[i]), corpus.masks[i]
            )

    def test_k_class_nearest_budget(self, corpus):
        for i in range(len(corpus.rows)):
            k = int(corpus.k_actual[i])
            expected = int(min(range(len(BUDGETS)),
                               key=lambda j: abs(BUDGETS[j] - k)))
            assert corpus.k_class[i] == expected

    def test_nearest_budget_class_basics(self):
        # BUDGETS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
        assert nearest_budget_class(1) == 0
        assert nearest_budget_class(3) == 1      # tie 2 vs 4 -> first (2)
        assert nearest_budget_class(96) == 6     # tie 64 vs 128 -> first (64)
        assert nearest_budget_class(97) == 7     # closer to 128
        assert nearest_budget_class(300) == 8    # closer to 256

    def test_states_have_valid_bit_depth(self, corpus):
        mask = (1 << 64) - 1
        for grid in (corpus.rows, corpus.masks, corpus.parent_rows):
            assert (grid & ~np.uint64(mask)).sum() == 0


class TestScoringAndDeltas:
    def test_deltas_consistent_with_sizes(self, corpus):
        for i in range(len(corpus.rows)):
            parent_size = corpus.parent_sizes[corpus.parent_of[i]]
            assert corpus.deltas[i] == parent_size - corpus.sizes[i]

    def test_split_counts_reported_with_all_buckets(self, corpus):
        counts = corpus_split_counts(corpus)
        for split in counts.values():
            assert set(split) == {"pairs", "positive", "negative", "neutral"}
            assert split["positive"] + split["negative"] + split["neutral"] \
                == split["pairs"]


class TestMetadataWriter:
    def test_canonical_and_validated(self, tmp_path: Path, corpus):
        meta = {
            "schema": CORPUS_SCHEMA,
            "seed": 5,
            "exact": False,
            "seconds": 1.5,
            "parents": 16,
            "candidates": 64,
            "width": 64,
            "height": 64,
            "splits": {
                "train": {"pairs": 40, "positive": 2, "negative": 20,
                          "neutral": 18},
                "validation": {"pairs": 12, "positive": 0, "negative": 8,
                               "neutral": 4},
                "test": {"pairs": 12, "positive": 1, "negative": 6,
                         "neutral": 5},
            },
            "files": {"tensors": "corpus.safetensors", "metadata": "meta.json"},
        }
        data = corpus_metadata_bytes(meta)
        assert data.endswith(b"\n")
        assert json.dumps(meta, sort_keys=True, separators=(",", ":")).encode() \
            in data

    def test_refusals(self):
        base = {
            "schema": CORPUS_SCHEMA,
            "seed": 1, "exact": True, "seconds": 1.0,
            "parents": 2, "candidates": 8, "width": 64, "height": 64,
            "splits": {
                "train": {"pairs": 4, "positive": 1, "negative": 2, "neutral": 1},
                "validation": {"pairs": 2, "positive": 0, "negative": 1,
                               "neutral": 1},
                "test": {"pairs": 2, "positive": 0, "negative": 1, "neutral": 1},
            },
            "files": {"tensors": "t", "metadata": "m"},
        }

        def refuse(mutate):
            bad = json.loads(json.dumps(base))
            mutate(bad)
            with pytest.raises(ValueError):
                validate_corpus_metadata(bad)

        refuse(lambda d: d.__setitem__("schema", "corpus-v2"))
        refuse(lambda d: d.__setitem__("parents", True))
        refuse(lambda d: d.__setitem__("exact", 1))
        refuse(lambda d: d.__setitem__("seconds", None))
        refuse(lambda d: d["splits"].pop("test"))
        refuse(lambda d: d["splits"]["train"].pop("neutral"))
        refuse(lambda d: d["splits"]["train"].__setitem__("positive", -1))
        refuse(lambda d: d["splits"]["train"].__setitem__("pairs", 1.5))
        refuse(lambda d: d.__setitem__("files", {"tensors": "t"}))

    def test_safetensors_roundtrip(self, corpus, tmp_path: Path):
        from safetensors.torch import load_file

        out = tmp_path / "corpus-v3"
        from e1_ml.dataset_v3 import save_corpus

        save_corpus(corpus, out, seed=5, seconds=1.0, exact=False)
        loaded = load_corpus(out)
        assert np.array_equal(loaded.rows, corpus.rows)
        assert np.array_equal(loaded.deltas, corpus.deltas)
        assert np.array_equal(loaded.split_of, corpus.split_of)
        raw = load_file(str(out / "corpus.safetensors"))
        assert set(raw) >= {"rows", "masks", "sizes", "deltas", "split"}
        meta = json.loads((out / "meta.json").read_text("utf-8"))
        assert meta["schema"] == CORPUS_SCHEMA
        validate_corpus_metadata(meta)
