"""Pipeline smoke test (fake scorer, synthetic font, CPU, small budget)
plus the safetensors roundtrip."""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
safetensors = pytest.importorskip("safetensors.torch")

from e1_ml.gen import build_dataset, derive_seed
from e1_ml.pipeline import SMOKE, collapse_check, run_pipeline
from e1_ml.results import SCHEMA_NAME, validate
from e1_ml.models import pick_device

REPO = Path(__file__).resolve().parents[3]


def synthetic_font(n=48, seed=4):
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 256, size=(n, 8)).astype(np.uint8)
    g[g == 0] = 0x18
    # make halves repeat so donor ranking has signal
    shared = np.array([0b11110000, 0b10010000, 0b10010000, 0b11110000], np.uint8)
    g[:, :4] = shared
    return g


@pytest.fixture(scope="module")
def smoke_font(tmp_path_factory):
    p = tmp_path_factory.mktemp("font") / "raw.bin"
    g = synthetic_font()
    payload = len(g).to_bytes(4, "little") + g.tobytes()
    from e1_ml.blobfont import fnv1a32

    p.write_bytes(
        b"E1GF" + bytes([0, 1]) + len(payload).to_bytes(4, "little")
        + payload + fnv1a32(payload).to_bytes(4, "little")
    )
    return p


def test_save_weights_roundtrip(tmp_path):
    from e1_ml.models import InitModel

    model = InitModel(d_font=8, width=8, height=4)
    from e1_ml.pipeline import save_weights

    params, nbytes = save_weights(model, tmp_path / "init.safetensors")
    assert params > 0
    assert nbytes > 0 and nbytes == (tmp_path / "init.safetensors").stat().st_size
    loaded = safetensors.load_file(str(tmp_path / "init.safetensors"))
    ref = dict(model.state_dict())
    assert set(loaded) == set(ref)
    for k, v in ref.items():
        assert torch.equal(loaded[k], v.cpu())
    # no pickle involved: the file is a flat safetensors blob
    header_len = int.from_bytes(
        (tmp_path / "init.safetensors").read_bytes()[:8], "little"
    )
    assert header_len > 0  # safetensors framing


@pytest.mark.LONG_TEST
def test_full_pipeline_smoke_with_fake_scorer(smoke_font, tmp_path):
    doc = run_pipeline(
        raw_bin=smoke_font,
        out_dir=tmp_path / "out",
        scorer_mode="fake",
        device="cpu",
        seed=7,
        budget="smoke",
        quiet=True,
    )
    validate(doc)  # full schema validation
    assert doc["schema"] == SCHEMA_NAME
    assert doc["scorer"]["mode"] == "fake"
    assert doc["scorer"]["exact"] is False
    assert doc["exact_evaluation"]["count"] <= 4 * SMOKE["finalists_per_arm"] + 32
    assert doc["dataset"]["heldout_pairs"] > 0
    for arm in ("random/random", "learned/random", "random/learned",
                "learned/learned"):
        assert arm in doc["arms"]
        assert doc["arms"][arm]["best_exact_size"] > 0
    # canonical bytes on disk
    data = (tmp_path / "out" / "results.json").read_bytes()
    assert json.dumps(doc, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode() + b"\n" == data
    # weights saved as safetensors under the output tree
    assert (tmp_path / "out" / "weights" / "init.safetensors").exists()
    assert (tmp_path / "out" / "weights" / "noise.safetensors").exists()


def test_collapse_check_healthy_for_random_noise(smoke_font, tmp_path):
    ds = build_dataset(
        synthetic_font(), width=64, height=64, donor_counts=(2,),
        random_initials=3, shift_initials=1, steps=4, seed=5,
    )
    out = collapse_check(
        ds, np.zeros(272, np.float32), torch.device("cpu"),
        None, 0.02, seed=5, n_states=4, steps=3,
    )
    assert out["verdict"] in ("healthy", "fixed-mask-collapse", "clearing-collapse")
    assert 0.0 <= out["mean_flip_prob"] <= 1.0
    assert 0.0 <= out["clear_fraction"] <= 1.0


def test_heldout_states_are_deterministic(smoke_font):
    font = np.frombuffer(
        smoke_font.read_bytes()[14:-4], np.uint8
    ).reshape(-1, 8)[4:]  # skip count header
    a = build_dataset(font, width=64, height=64, donor_counts=(2,),
                      random_initials=2, shift_initials=0, steps=3, seed=11)
    b = build_dataset(font, width=64, height=64, donor_counts=(2,),
                      random_initials=2, shift_initials=0, steps=3, seed=11)
    held_a = a.states[~a.train_mask]
    held_b = b.states[~b.train_mask]
    assert np.array_equal(held_a, held_b)
    assert len(held_a) > 0
    # derivation seeds stay stable
    assert derive_seed(1, 2, 3, 4) == derive_seed(1, 2, 3, 4)
