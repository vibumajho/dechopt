"""v3 network tests: shapes, bit depth, fonts, param budgets, losses."""

import numpy as np
import pytest
import torch

from e1_ml.models_v3 import (
    ActorV3,
    CriticV3,
    FontEncoderV3,
    InitializerV3,
    pairwise_ranking_loss,
    spearman_correlation,
)
from e1_ml.models import pack_bit_matrix


DEVICE = torch.device("cpu")


class TestFontEncoderV3:
    def test_embedding_shape_128(self):
        enc = FontEncoderV3()
        glyphs = torch.rand(6953, 1, 8, 8)
        emb = enc(glyphs)
        assert emb.shape == (128,)

    def test_gradient_flows_to_conv_layers(self):
        enc = FontEncoderV3()
        glyphs = torch.rand(64, 1, 8, 8, requires_grad=False)
        out = enc(glyphs)
        out.sum().backward()
        assert enc.conv1.weight.grad is not None

    def test_different_fonts_give_different_embeddings(self):
        enc = FontEncoderV3()
        a = enc(torch.zeros(100, 1, 8, 8))
        b = enc(torch.ones(100, 1, 8, 8))
        assert not torch.allclose(a, b)


class TestInitializerV3:
    def test_output_shapes(self):
        model = InitializerV3()
        score, ink_logits = model(torch.randn(2, 128), torch.randn(2, 32),
                                  torch.tensor([0, 7]))
        assert score.shape == (2, 1, 64, 64)
        assert ink_logits.shape == (2, 8)

    def test_gumbel_topk_respects_ink_budget(self):
        model = InitializerV3()
        score, ink_logits = model(torch.randn(1, 128), torch.randn(1, 32),
                                  torch.zeros(1, dtype=torch.long))
        scores = score[0, 0].detach().numpy().astype(np.float64)
        from e1_ml.sampling_v3 import sample_ink_budget, gumbel_topk_indices

        ink = sample_ink_budget(ink_logits[0].detach().numpy(),
                                np.random.default_rng(0))
        assert ink in (64, 128, 256, 512, 1024, 1536, 2048, 3072)
        idx = gumbel_topk_indices(scores.reshape(-1), min(ink, 4096),
                                  np.random.default_rng(1))
        assert len(idx) == min(ink, 4096)  # exactly the sampled budget

    def test_independent_z_gives_different_scores(self):
        model = InitializerV3()
        font = torch.randn(1, 128)
        s1, _ = model(font, torch.randn(1, 32), torch.zeros(1, dtype=torch.long))
        s2, _ = model(font, torch.randn(1, 32, generator=torch.Generator().manual_seed(9)),
                      torch.zeros(1, dtype=torch.long))
        assert not torch.allclose(s1, s2)

    def test_param_budget(self):
        model = InitializerV3()
        params = sum(p.numel() for p in model.parameters())
        assert 100_000 < params < 2_000_000


class TestActorV3:
    def test_output_shapes(self):
        model = ActorV3()
        atlas = torch.rand(3, 1, 64, 64)
        stop, budget, flips = model(atlas, torch.randn(3, 128),
                                    torch.tensor([1, 2, 3]),
                                    torch.full((3, 8), 0.5))
        assert stop.shape == (3,)
        assert budget.shape == (3, 9)
        assert flips.shape == (3, 1, 64, 64)

    def test_no_trajectory_origin_input(self):
        import inspect

        params = inspect.signature(ActorV3.forward).parameters
        assert list(params) == ["self", "atlas", "font_vec", "step_idx",
                                "budget_ctx"]

    def test_flip_scores_vary_with_atlas(self):
        torch.manual_seed(1)
        model = ActorV3()
        ctx = torch.full((1, 8), 0.25)
        font = torch.randn(1, 128)
        a = model(torch.rand(1, 1, 64, 64), font, torch.tensor([[2]]), ctx)[2]
        b = model(torch.rand(1, 1, 64, 64), font, torch.tensor([[2]]), ctx)[2]
        assert not torch.allclose(a, b)

    def test_step_embedding_reaches_logits(self):
        torch.manual_seed(2)
        model = ActorV3()
        atlas = torch.rand(1, 1, 64, 64)
        font = torch.randn(1, 128)
        ctx = torch.full((1, 8), 0.25)
        out = [model(atlas, font, torch.tensor([[s]]), ctx) for s in (1, 5, 20)]
        assert not torch.allclose(out[0][2], out[1][2])

    def test_flip_scores_respect_bit_depth(self):
        model = ActorV3()
        _, _, flips = model(torch.rand(2, 1, 64, 64), torch.randn(2, 128),
                            torch.tensor([[1, 2]]), torch.full((2, 8), 0.25))
        rows = pack_bit_matrix((flips > 0).detach().cpu().numpy()[:, 0])
        assert rows.dtype == np.uint64
        assert (rows & ~np.uint64((1 << 64) - 1)).sum() == 0

    def test_param_budget(self):
        model = ActorV3()
        params = sum(p.numel() for p in model.parameters())
        assert 50_000 < params < 1_200_000


class TestCriticV3:
    def test_output_shapes(self):
        model = CriticV3()
        size, rank, value = model(torch.rand(4, 1, 64, 64), torch.randn(4, 128))
        assert size.shape == (4,) and rank.shape == (4,) and value.shape == (4,)

    def test_size_normalized_units(self):
        model = CriticV3()
        with torch.no_grad():
            size, _, _ = model(torch.rand(8, 1, 64, 64), torch.randn(8, 128))
        # bytes/4096 with byte counts around 40k -> size around 10
        assert 0.0 < float(size.abs().mean()) < 100.0

    def test_param_budget_smaller_than_actor(self):
        critic = CriticV3()
        actor = ActorV3()
        pc = sum(p.numel() for p in critic.parameters())
        pa = sum(p.numel() for p in actor.parameters())
        assert pc < pa  # "smaller spatial encoder"


class TestLosses:
    def test_pairwise_ranking_loss_prefers_smaller_size(self):
        rank = torch.tensor([2.0, 1.0])     # candidate 0 ranks higher
        sizes = torch.tensor([100.0, 200.0])  # candidate 0 is smaller
        parents = torch.tensor([7, 7])
        good = pairwise_ranking_loss(rank, sizes, parents)
        bad = pairwise_ranking_loss(-rank, sizes, parents)
        assert float(good) < float(bad)

    def test_pairwise_ranking_ignores_cross_parent_pairs(self):
        rank = torch.tensor([2.0, 1.0])
        sizes = torch.tensor([100.0, 200.0])
        diff_parents = torch.tensor([1, 2])
        assert float(pairwise_ranking_loss(rank, sizes, diff_parents)) == 0.0

    def test_pairwise_ranking_ignores_ties(self):
        rank = torch.tensor([2.0, 1.0])
        sizes = torch.tensor([150.0, 150.0])  # equal: no known order
        parents = torch.tensor([7, 7])
        assert float(pairwise_ranking_loss(rank, sizes, parents)) == 0.0

    def test_ranking_loss_gradient(self):
        rank = torch.randn(4, requires_grad=True)
        sizes = torch.tensor([300.0, 100.0, 200.0, 150.0])
        parents = torch.tensor([1, 1, 2, 2])
        loss = pairwise_ranking_loss(rank, sizes, parents)
        assert loss.requires_grad
        loss.backward()
        assert rank.grad is not None

    def test_spearman_perfect_and_inverse(self):
        pred = np.array([1.0, 2.0, 3.0, 4.0])
        assert spearman_correlation(pred, np.array([10., 20., 30., 40.])) == 1.0
        assert abs(spearman_correlation(pred, np.array([40., 30., 20., 10.])) + 1.0) < 1e-9

    def test_spearman_handles_ties(self):
        pred = np.array([1.0, 2.0, 2.0, 4.0])
        target = np.array([1.0, 2.5, 2.5, 4.0])
        assert spearman_correlation(pred, target) > 0.9
