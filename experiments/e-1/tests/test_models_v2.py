"""v2 architecture, anti-collapse loss, policy and determinism tests."""

import numpy as np
import torch

from e1_ml.models import (
    InitModelV2,
    NoiseModelV2,
    component_diversity_penalty,
    cross_state_similarity_penalty,
    mixture_flip_mask,
    soft_jaccard_matrix,
)
import pytest


DEVICE = torch.device("cpu")


class TestInitModelV2:
    def test_output_shape(self):
        model = InitModelV2(d_font=272)
        logits = model(torch.randn(3, 272), torch.randn(3, 16))
        assert logits.shape == (3, 64, 64)

    def test_fixed_grid_geometry(self):
        with pytest.raises(ValueError, match="64x64"):
            InitModelV2(d_font=8, width=32, height=32)

    def test_stochastic_latent_diversity(self):
        torch.manual_seed(0)
        model = InitModelV2(d_font=272)
        font = torch.randn(1, 272)
        zs = [torch.randn(1, 16, generator=torch.Generator().manual_seed(s))
              for s in range(6)]
        logits = torch.cat([model(font, z) for z in zs], dim=0)
        # An untrained decoder can sit on one side of the 0 threshold, but
        # the seed must reach the logits at all; post-training state
        # diversity is asserted by the pipeline smoke test's arm metrics.
        assert float(logits.detach().std(dim=0).mean()) > 0
        assert not torch.allclose(logits[0], logits[1])

    def test_param_budget(self):
        model = InitModelV2(d_font=272)
        params = sum(p.numel() for p in model.parameters())
        assert 100_000 < params < 2_000_000  # bounded, spatial (not flat 4MB MLP)


class TestNoiseModelV2:
    def test_mixture_output_shapes(self):
        model = NoiseModelV2(d_font=272, components=4)
        mix, comp = model(torch.rand(2, 1, 64, 64), torch.randn(2, 272),
                          torch.rand(2, 4))
        assert mix.shape == (2, 4)
        assert comp.shape == (2, 4, 64, 64)

    def test_marginal_in_unit_range_and_weights_sum_to_one(self):
        model = NoiseModelV2(d_font=272)
        mix, comp = model(torch.rand(1, 1, 64, 64), torch.randn(1, 272),
                          torch.rand(1, 4))
        p = model.marginal(mix, comp)
        assert p.shape == (1, 64, 64)
        assert (p >= 0).all() and (p <= 1).all()
        pi = torch.softmax(mix, dim=-1)
        assert torch.allclose(pi.sum(dim=-1), torch.ones(1), atol=1e-5)

    def test_no_trajectory_origin_input(self):
        import inspect

        params = inspect.signature(NoiseModelV2.forward).parameters
        assert list(params) == ["self", "atlas_bits", "font_vec", "ctx"]

    def test_flip_budget_conditioning(self):
        torch.manual_seed(3)
        model = NoiseModelV2(d_font=272)
        x = (torch.rand(1, 1, 64, 64) > 0.5).float()
        font = torch.randn(1, 272)
        ctx_low = torch.tensor([[0.5, 0.2, 0.3, 0.005]])
        ctx_high = torch.tensor([[0.5, 0.2, 0.3, 0.09]])
        with torch.no_grad():
            mix1, comp1 = model(x, font, ctx_low)
            mix2, comp2 = model(x, font, ctx_high)
        assert not torch.allclose(comp1, comp2)  # budget reaches the masks
        assert not torch.allclose(mix1, mix2)    # budget reaches the mixture

    def test_param_budget(self):
        model = NoiseModelV2(d_font=272)
        params = sum(p.numel() for p in model.parameters())
        assert 50_000 < params < 500_000  # deeper multi-scale, still bounded


class TestAntiCollapseLosses:
    @staticmethod
    def _confident_sparse(rows: int, cols: int, count: int) -> torch.Tensor:
        """Maps with ``count`` confident (p=0.99) pixels per row at shared
        positions and zero background — the collapsed-policy shape the
        penalty must catch."""
        p = torch.zeros(rows, cols)
        idx = torch.arange(count)
        p[:, idx] = 0.99
        return p

    def test_soft_jaccard_of_identical_maps_is_one(self):
        # Identical CONFIDENT SPARSE maps -> soft-Jaccard ~ 1
        # (the penalty's semantics: catch identical confident masks).
        p = self._confident_sparse(4, 4096, 40)
        j = soft_jaccard_matrix(p)
        assert (j > 0.8).all()

    def test_cross_state_penalty_zero_for_distinct_positive(self):
        # Disjoint confident pixels -> jaccard 0 -> no penalty.
        eye = torch.eye(4096)[:8] * 0.9
        small = cross_state_similarity_penalty(eye, tau=0.05)
        assert float(small) == 0.0
        # Identical confident sparse masks -> heavy penalty.
        same = self._confident_sparse(8, 4096, 40)
        big = cross_state_similarity_penalty(same, tau=0.05)
        assert float(big) > 0.5

    def test_cross_state_penalty_is_differentiable(self):
        p = (torch.rand(4, 64, 64, requires_grad=True))
        loss = cross_state_similarity_penalty(torch.sigmoid(p))
        assert loss.requires_grad
        loss.backward()
        assert p.grad is not None

    def test_component_diversity_penalty(self):
        # K identical confident components -> high jaccard -> penalty
        comp = self._confident_sparse(1, 4096, 40).repeat(1, 4, 1)
        big = component_diversity_penalty(comp, tau=0.1)
        assert float(big) > 0.3
        # Near-disjoint components -> penalty ~ 0
        a = torch.zeros(1, 1, 64, 64); a[0, 0, :, :32] = 0.9
        b = torch.zeros(1, 1, 64, 64); b[0, 0, :, 32:] = 0.9
        small = component_diversity_penalty(torch.cat([a, b], dim=1), tau=0.1)
        assert float(small) < 0.01

    def test_low_confidence_identical_maps_not_heavily_penalized(self):
        """Identical *uncertain* distributions (uniform ~0.03 everywhere)
        sample independent sparse masks — that is noise, not fixed-mask
        collapse; the expected-Jaccard penalty must not fire on them."""
        p = torch.full((4, 4096), 0.03)
        j = soft_jaccard_matrix(p)
        assert (j < 0.05).all()

    def test_penalty_activates_during_training_step(self):
        """A constant-output model must receive gradient pressure from the
        cross-state penalty (regression test for the v1 collapse)."""
        torch.manual_seed(5)
        model = NoiseModelV2(d_font=272, components=2)
        x = torch.rand(6, 1, 64, 64)
        font = torch.randn(6, 272)
        ctx = torch.rand(6, 4)
        mix, comp = model(x, font, ctx)
        p = model.marginal(mix, comp)
        loss = cross_state_similarity_penalty(p, tau=0.05)
        loss.backward()
        grads = [n for n, q in model.named_parameters()
                 if q.grad is not None and q.grad.abs().sum() > 0]
        assert grads, "cross-state penalty produced no gradients"


class TestMixturePolicy:
    def _model(self):
        torch.manual_seed(7)
        return NoiseModelV2(d_font=272, components=4)

    def test_deterministic_given_rng(self):
        model = self._model()
        rows = np.random.default_rng(1).integers(0, 2**32, size=(64,)).astype(np.uint64)
        feats = np.zeros(272, np.float32)
        ctx = np.array([0.5, 0.2, 0.3, 0.02], np.float32)
        m1, p1 = mixture_flip_mask(model, rows, 64, 64, feats, DEVICE, ctx,
                                   np.random.default_rng(42))
        m2, p2 = mixture_flip_mask(model, rows, 64, 64, feats, DEVICE, ctx,
                                   np.random.default_rng(42))
        assert np.array_equal(m1, m2)
        assert p1 == p2

    def test_stochastic_across_rngs(self):
        model = self._model()
        rows = np.random.default_rng(1).integers(0, 2**32, size=(64,)).astype(np.uint64)
        feats = np.zeros(272, np.float32)
        ctx = np.array([0.5, 0.2, 0.3, 0.02], np.float32)
        masks = [
            mixture_flip_mask(model, rows, 64, 64, feats, DEVICE, ctx,
                              np.random.default_rng(s))[0]
            for s in range(4)
        ]
        assert not all(np.array_equal(masks[0], m) for m in masks[1:])

    def test_mask_is_binary_and_budget_shaped(self):
        model = self._model()
        rows = np.zeros(64, np.uint64)
        feats = np.zeros(272, np.float32)
        mask, p = mixture_flip_mask(
            model, rows, 64, 64, feats, DEVICE,
            np.array([0.5, 0.0, 0.0, 0.02], np.float32),
            np.random.default_rng(3),
        )
        assert mask.dtype == np.bool_
        assert mask.shape == (64, 64)
        assert 0.0 <= p <= 1.0

    def test_multiple_masks_per_state_differ(self):
        """The point of the mixture: several independent masks per state
        must be able to differ (not one deterministic mean mask)."""
        model = self._model()
        rows = np.random.default_rng(2).integers(0, 2**32, size=(64,)).astype(np.uint64)
        feats = np.zeros(272, np.float32)
        ctx = np.array([0.5, 0.2, 0.3, 0.05], np.float32)
        masks = [
            mixture_flip_mask(model, rows, 64, 64, feats, DEVICE, ctx,
                              np.random.default_rng(100 + s))[0]
            for s in range(6)
        ]
        pairs = sum(
            1 for i in range(6) for j in range(i + 1, 6)
            if not np.array_equal(masks[i], masks[j])
        )
        assert pairs >= 10  # 15 pairs; at most a few identical


class TestSavedModelInference:
    def test_saved_weights_reproduce_bitwise(self, tmp_path):
        from e1_ml.pipeline import save_weights

        torch.manual_seed(9)
        model = NoiseModelV2(d_font=32, components=3)
        path = tmp_path / "noise-v2.safetensors"
        save_weights(model, path)

        from safetensors.torch import load_file

        state = load_file(str(path))
        fresh = NoiseModelV2(d_font=32, components=3)
        fresh.load_state_dict(state, strict=True)
        fresh.eval()

        x = (torch.rand(1, 1, 64, 64) > 0.5).float()
        font = torch.randn(1, 32)
        ctx = torch.tensor([[0.5, 0.2, 0.3, 0.02]])
        with torch.no_grad():
            a_mix, a_comp = model(x, font, ctx)
            b_mix, b_comp = fresh(x, font, ctx)
        assert torch.equal(a_mix, b_mix)
        assert torch.equal(a_comp, b_comp)
        # repeated inference is deterministic
        with torch.no_grad():
            c_mix, c_comp = fresh(x, font, ctx)
        assert torch.equal(b_mix, c_mix) and torch.equal(b_comp, c_comp)


class TestPerturbationAndWeights:
    def test_perturb_pair_deterministic_and_valid(self):
        from e1_ml.pipeline import perturb_pair

        rng = np.random.default_rng(11)
        src = (np.random.default_rng(12).random((64, 64)) < 0.2)
        x1, m1 = perturb_pair(src, 0.02, np.random.default_rng(11))
        x2, m2 = perturb_pair(src, 0.02, np.random.default_rng(11))
        assert np.array_equal(x1, x2) and np.array_equal(m1, m2)
        assert np.array_equal(x1, src ^ m1)  # x XOR aug consistency
        density = m1.mean()
        assert 0.0 < density < 0.2  # small counterfactual mask

    def test_perturbation_changes_state(self):
        from e1_ml.pipeline import perturb_pair

        src = np.zeros((64, 64), bool)
        x, m = perturb_pair(src, 0.05, np.random.default_rng(1))
        assert m.any() and x.any()  # a fresh transition was synthesized

    def test_exact_weights_ordering_and_bounds(self):
        from e1_ml.pipeline import exact_weights

        w = exact_weights(np.array([-100.0, -8.0, 0.0, 4.0, 100.0]))
        assert w[3] > w[2] > w[1]          # improvement upweights
        assert w[0] == 0.25 and w[4] == 4.0  # clipped
        assert w[2] == 1.0                  # no delta -> neutral
