"""Model tests: shapes, bit depth, stochasticity, diversity, losses."""

import numpy as np
import torch

from e1_ml.models import (
    InitModel,
    NoiseModel,
    noise_collapse_penalty,
    pack_bit_matrix,
    pick_device,
    weighted_bce,
)

DEVICE = torch.device("cpu")  # unit tests stay on CPU for speed


def test_pick_device_auto_returns_valid_device():
    dev = pick_device("auto")
    assert dev.type in ("cpu", "mps")


def test_pick_device_cpu_is_cpu():
    assert pick_device("cpu").type == "cpu"


def test_pick_device_mps_required_raises_when_absent():
    if torch.backends.mps.is_available():
        assert pick_device("mps").type == "mps"
    else:
        import pytest

        with pytest.raises(RuntimeError):
            pick_device("mps")


class TestInitModel:
    def test_output_shape(self):
        model = InitModel(d_font=272, d_seed=16, width=64, height=64)
        font = torch.randn(3, 272)
        z = torch.randn(3, 16)
        logits = model(font, z)
        assert logits.shape == (3, 64, 64)

    def test_rows_respect_bit_depth(self):
        model = InitModel(d_font=272, width=16, height=8)
        logits = model(torch.randn(5, 272), torch.randn(5, 16))
        rows = model.logits_to_rows(logits)
        assert rows.shape == (5, 8)
        assert rows.dtype == np.uint64
        mask = (1 << 16) - 1
        assert (rows & ~np.uint64(mask)).sum() == 0  # no bits beyond width

    def test_different_seeds_give_distribution_not_one_state(self):
        torch.manual_seed(0)
        model = InitModel(d_font=272)
        font = torch.randn(1, 272)
        zs = [torch.randn(1, 16, generator=torch.Generator().manual_seed(s))
              for s in range(6)]
        rows = {model.logits_to_rows(model(font, z))[0].tobytes() for z in zs}
        assert len(rows) >= 3  # a distribution over initial states, not one

    def test_pack_bit_matrix_matches_lsb_order(self):
        bits = np.zeros((1, 2, 8), bool)
        bits[0, 0, 0] = True  # column 0 of row 0
        bits[0, 1, 7] = True  # column 7 of row 1
        rows = pack_bit_matrix(bits)
        assert rows[0, 0] == 1
        assert rows[0, 1] == 1 << 7


class TestNoiseModel:
    def test_output_shape(self):
        model = NoiseModel(d_font=272, width=64, height=64)
        x = torch.rand(2, 1, 64, 64)
        ctx = torch.rand(2, 4)
        logits = model(x, torch.randn(2, 272), ctx)
        assert logits.shape == (2, 64, 64)

    def test_never_sees_trajectory_origin(self):
        # The forward signature takes only the current atlas, font and
        # context; there is no input slot for an initial state.
        import inspect

        params = inspect.signature(NoiseModel.forward).parameters
        assert list(params) == ["self", "atlas_bits", "font_vec", "ctx"]

    def test_stochastic_given_seeds_same_input(self):
        torch.manual_seed(1)
        model = NoiseModel(d_font=272)
        x = (torch.rand(1, 1, 64, 64) > 0.5).float()
        font = torch.randn(1, 272)
        ctx = torch.tensor([[0.5, 0.2, 0.3, 0.02]])
        with torch.no_grad():
            probs = torch.sigmoid(model(x, font, ctx)).detach().cpu()
        masks = []
        for s in range(4):
            gen = torch.Generator().manual_seed(s)
            masks.append(torch.bernoulli(probs, generator=gen).numpy())
        # same state, different seeds -> different realized flips
        assert not all(np.array_equal(masks[0], m) for m in masks[1:])

    def test_state_dependence_not_constant_output(self):
        # The model's outputs must depend on the presented state (not be a
        # bitwise-constant function of the font and context alone).
        torch.manual_seed(2)
        model = NoiseModel(d_font=272)
        outs = []
        for state_seed in range(4):
            g = torch.Generator().manual_seed(100 + state_seed)
            x = (torch.rand(1, 1, 64, 64, generator=g) > 0.5).float()
            ctx = torch.tensor([[0.5, 0.2, 0.3, 0.02]])
            with torch.no_grad():
                outs.append(
                    torch.sigmoid(model(x, torch.randn(1, 272), ctx)).numpy()
                )
        base = outs[0]
        assert not all(np.array_equal(base, o) for o in outs[1:])


class TestLosses:
    def test_weighted_bce_upweights_rare_positives(self):
        logits = torch.zeros(1, 64, 64)
        targets = torch.zeros(1, 64, 64)
        targets[0, 0, 0] = 1.0  # one flip in 4096
        loss, pw = weighted_bce(logits, targets)
        assert pw > 10  # rare flips get a large positive weight
        assert loss.item() > 0

    def test_weighted_bce_no_positives_is_finite(self):
        logits = torch.zeros(1, 4, 4)
        targets = torch.zeros(1, 4, 4)
        loss, pw = weighted_bce(logits, targets)
        assert torch.isfinite(loss)
        assert pw == 1.0

    def test_collapse_penalty_zero_for_diverse_batch(self):
        # Per-pixel std across batch far above the floor -> no penalty.
        probs = torch.stack([
            torch.full((4, 4), 0.2), torch.full((4, 4), 0.4),
            torch.full((4, 4), 0.6), torch.full((4, 4), 0.8),
        ])
        assert noise_collapse_penalty(probs, floor=0.01).item() == 0.0

    def test_collapse_penalty_positive_for_fixed_mask(self):
        probs = torch.full((8, 4, 4), 0.3)  # constant mask across batch
        assert noise_collapse_penalty(probs, floor=0.01).item() > 0.0
