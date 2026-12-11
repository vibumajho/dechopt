"""v3 sampling tests: exact Top-k cardinality, Stop semantics, relaxed
Top-k gradient flow, deterministic hard inference, no empty non-Stop
action."""

import numpy as np
import pytest
import torch

from e1_ml.sampling_v3 import (
    BUDGETS,
    INK_BUDGETS,
    gumbel_noise,
    gumbel_topk_indices,
    hard_actor_action,
    mask_to_rows,
    plackett_luce_logprob,
    relaxed_topk,
    sample_budget_class,
    sample_stop,
    topk_mask,
)


class TestGumbelTopK:
    @pytest.mark.parametrize("k", [1, 2, 4, 8, 16, 32, 64, 128, 256])
    def test_exact_cardinality_no_duplicates(self, k):
        rng = np.random.default_rng(0)
        scores = rng.standard_normal(4096)
        idx = gumbel_topk_indices(scores, k, rng)
        assert len(idx) == k                       # exact cardinality
        assert len(set(idx.tolist())) == k         # no duplicates
        assert idx.min() >= 0 and idx.max() < 4096

    def test_deterministic_per_rng(self):
        rng = np.random.default_rng(7)
        scores = np.random.default_rng(8).standard_normal(1024)
        a = gumbel_topk_indices(scores, 16, np.random.default_rng(7))
        b = gumbel_topk_indices(scores, 16, np.random.default_rng(7))
        assert np.array_equal(a, b)
        c = gumbel_topk_indices(scores, 16, np.random.default_rng(9))
        assert not np.array_equal(a, c)

    def test_strongly_preferred_pixel_always_selected(self):
        scores = np.zeros(256)
        scores[123] = 100.0  # overwhelming preference
        for seed in range(10):
            idx = gumbel_topk_indices(scores, 1, np.random.default_rng(seed))
            assert int(idx[0]) == 123

    def test_k_bounds_enforced(self):
        rng = np.random.default_rng(1)
        scores = rng.standard_normal(8)
        with pytest.raises(ValueError):
            gumbel_topk_indices(scores, 0, rng)
        with pytest.raises(ValueError):
            gumbel_topk_indices(scores, 9, rng)

    def test_mask_shape_and_count(self):
        rng = np.random.default_rng(2)
        mask = topk_mask(rng.standard_normal(4096), 32, rng, (64, 64))
        assert mask.shape == (64, 64)
        assert mask.dtype == np.bool_
        assert int(mask.sum()) == 32

    def test_mask_to_rows_lsb(self):
        mask = np.zeros((2, 8), bool)
        mask[0, 0] = True   # column 0 -> bit 0
        mask[1, 7] = True   # column 7 -> bit 7
        rows = mask_to_rows(mask)
        assert rows[0] == 1 and rows[1] == 1 << 7


class TestStop:
    def test_strong_stop_logit_always_stops(self):
        for seed in range(20):
            assert sample_stop(+8.0, np.random.default_rng(seed)) is True

    def test_strong_flip_logit_never_stops(self):
        for seed in range(20):
            assert sample_stop(-8.0, np.random.default_rng(seed)) is False

    def test_stop_is_probabilistic_near_zero(self):
        outcomes = {sample_stop(0.0, np.random.default_rng(s)) for s in range(40)}
        assert len(outcomes) == 2  # both branches occur


class TestBudgetSampling:
    def test_deterministic_and_in_range(self):
        rng_logits = np.random.default_rng(3).standard_normal(9)
        a = sample_budget_class(rng_logits, np.random.default_rng(4))
        b = sample_budget_class(rng_logits, np.random.default_rng(4))
        assert a == b and 0 <= a < 9

    def test_huge_logit_wins(self):
        logits = np.full(9, -5.0)
        logits[4] = +10.0  # budget 16
        for seed in range(10):
            assert sample_budget_class(logits, np.random.default_rng(seed)) == 4

    def test_wrong_shape_refused(self):
        with pytest.raises(ValueError):
            sample_budget_class(np.zeros(8), np.random.default_rng(0))

    def test_ink_budget_from_logits(self):
        logits = np.full(8, -5.0)
        logits[4] = +10.0  # INK_BUDGETS[4] == 1024
        assert sample_ink_budget_val(logits) == 1024
        assert INK_BUDGETS[4] == 1024
        logits[7] = +11.0  # a stronger different bin wins
        assert sample_ink_budget_val(logits) == 3072


def sample_ink_budget_val(logits):
    from e1_ml.sampling_v3 import sample_ink_budget

    return sample_ink_budget(logits, np.random.default_rng(0))


class TestRelaxedTopK:
    def test_forward_cardinality_exactly_k(self):
        torch.manual_seed(0)
        scores = torch.randn(4, 4096)
        for k in (1, 8, 64):
            _, hard = relaxed_topk(scores, k, tau=0.5)
            assert hard.shape == (4, 4096)
            assert torch.equal(hard.sum(dim=-1), torch.full((4,), float(k)))

    def test_straight_through_gradient_flow(self):
        torch.manual_seed(1)
        scores = torch.randn(2, 4096, requires_grad=True)
        y, hard = relaxed_topk(scores, 8, tau=1.0)
        # forward value equals the hard mask
        assert torch.equal(y.detach(), hard)
        # and carries gradients from the relaxation
        y.sum().backward()
        assert scores.grad is not None
        assert scores.grad.abs().sum() > 0

    def test_temperature_affects_softness(self):
        torch.manual_seed(2)
        scores = torch.randn(1, 512)
        soft_hi, _ = relaxed_topk(scores, 4, tau=4.0)
        soft_lo, _ = relaxed_topk(scores, 4, tau=0.1)
        # low temperature pushes intermediate soft values toward 0/1
        mid_hi = float(((soft_hi > 0.05) & (soft_hi < 0.95)).sum())
        mid_lo = float(((soft_lo > 0.05) & (soft_lo < 0.95)).sum())
        assert mid_lo <= mid_hi

    def test_k_bounds(self):
        with pytest.raises(ValueError):
            relaxed_topk(torch.randn(1, 16), 0, tau=1.0)
        with pytest.raises(ValueError):
            relaxed_topk(torch.randn(1, 16), 17, tau=1.0)


class TestPlackettLuce:
    def test_logprob_finite_and_negative(self):
        scores = torch.randn(3, 64)
        chosen = torch.tensor([[0, 5, 9], [1, 2, 3], [7, 7 % 64, 10]])
        lp = plackett_luce_logprob(scores, chosen)
        assert lp.shape == (3,)
        assert torch.isfinite(lp).all() and (lp < 0).all()

    def test_grad_flows_to_scores(self):
        scores = torch.randn(1, 64, requires_grad=True)
        chosen = torch.tensor([[3, 10, 40]])
        plackett_luce_logprob(scores, chosen).backward()
        assert scores.grad is not None
        assert scores.grad.abs().sum() > 0


class TestHardActorAction:
    def test_never_empty_when_not_stopped(self):
        rng_scores = np.random.default_rng(5)
        for seed in range(60):
            rng = np.random.default_rng(seed)
            stopped, k, mask = hard_actor_action(
                -6.0, rng.standard_normal(9), rng_scores.standard_normal(4096), rng
            )
            if not stopped:
                assert k in BUDGETS and k >= 1     # no empty non-Stop action
                assert int(mask.sum()) == k        # exact cardinality
                assert mask.dtype == np.bool_

    def test_stop_returns_empty_mask_semantics(self):
        rng = np.random.default_rng(0)
        stopped, k, mask = hard_actor_action(
            +6.0, np.zeros(9), np.zeros(4096), rng
        )
        assert stopped is True
        assert k == 0
        assert int(mask.sum()) == 0  # Stop is the ONLY zero-flip action

    def test_deterministic_given_seed(self):
        rng_scores = np.random.default_rng(11).standard_normal(4096)
        logits = np.random.default_rng(12).standard_normal(9)
        a = hard_actor_action(0.0, logits, rng_scores, np.random.default_rng(13))
        b = hard_actor_action(0.0, logits, rng_scores, np.random.default_rng(13))
        assert a[0] == b[0] and a[1] == b[1] and np.array_equal(a[2], b[2])
