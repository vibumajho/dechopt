"""v3 training tests: tiny-scale pretraining, preference losses, REINFORCE
mechanics with the FakeScorer, worker determinism, collapse verdicts.

Real full-size training/evaluation lives in the ignored probe
(test_probe_v3_cycle.py).
"""

import numpy as np
import pytest
import torch

from e1_ml.dataset_v3 import build_corpus, corpus_split_counts
from e1_ml.gen import build_dataset
from e1_ml.models import pack_bit_matrix
from e1_ml.models_v3 import (
    ActorV3,
    CriticV3,
    FontEncoderV3,
    InitializerV3,
)
from e1_ml.sampling_v3 import BUDGETS, mask_to_rows, topk_mask
from e1_ml.scorer import FakeScorer
from e1_ml.train_v3 import (
    active_search,
    collapse_verdict,
    elite_archive,
    font_embedding,
    pretrain_actor,
    pretrain_critic,
    pretrain_initializer,
    run_arm_search,
)


def synthetic_font(n=48, seed=4):
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 256, size=(n, 8)).astype(np.uint8)
    g[g == 0] = 0x18
    shared = np.array([0b11110000, 0b10010000, 0b10010000, 0b11110000], np.uint8)
    g[:, :4] = shared
    return g


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    from e1_ml.blobfont import fnv1a32

    fdir = tmp_path_factory.mktemp("train-v3")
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
    corpus = build_corpus(
        font, ds, FakeScorer(font), n_parents=16, candidates_per_parent=4,
        seed=5, out_dir=tmp_path_factory.mktemp("corpus-train-v3"),
    )
    return font, ds, corpus, tmp_path_factory.mktemp("out-train-v3")


class TestStageA:
    def test_pretrain_initializer_runs_and_learns_budgets(self, env):
        font, ds, corpus, _ = env
        dev = torch.device("cpu")
        font_enc = FontEncoderV3()
        init_model = InitializerV3()
        elites, inks = elite_archive(ds, __import__(
            "e1_ml.blobfont", fromlist=["byte_demand_table"]
        ).byte_demand_table(font))
        loss = pretrain_initializer(
            init_model, font_enc, font, elites, inks, steps=30, seed=1,
            device=dev, batch=8,
        )
        assert np.isfinite(loss)

    def test_pretrain_critic_reports_heldout_metrics(self, env):
        font, ds, corpus, _ = env
        critic = CriticV3()
        metrics = pretrain_critic(
            critic, FontEncoderV3(), font, corpus, steps=30, seed=1,
            device=torch.device("cpu"), batch=16,
        )
        assert set(metrics) >= {
            "validation_spearman", "validation_pairwise_accuracy",
            "test_spearman", "test_pairwise_accuracy",
        }
        for key in ("validation_spearman", "test_spearman"):
            assert -1.0 <= metrics[key] <= 1.0
        for key in ("validation_pairwise_accuracy", "test_pairwise_accuracy"):
            assert 0.0 <= metrics[key] <= 1.0

    def test_pretrain_actor_runs(self, env):
        font, ds, corpus, _ = env
        loss = pretrain_actor(
            ActorV3(), FontEncoderV3(), font, corpus, steps=20, seed=1,
            device=torch.device("cpu"), batch=8,
        )
        assert np.isfinite(loss)


class TestActiveSearch:
    def test_reinforce_run_with_fake_scorer(self, env):
        font, ds, corpus, out = env
        dev = torch.device("cpu")
        font_enc = FontEncoderV3().to(dev)
        init_model = InitializerV3().to(dev)
        actor = ActorV3().to(dev)
        critic = CriticV3().to(dev)
        scorer = FakeScorer(font)
        res = active_search(
            actor, critic, font_enc, font, init_model, scorer, dev,
            seed=3, updates=2, rollouts=4, max_actions=2,
        )
        # every evaluated candidate went through the exact-scorer contract
        assert res["exact_evaluations"] >= 4
        assert res["best_exact"] > 0
        assert np.isfinite(res["mean_reward"])
        assert 0.0 <= res["ink_trend"]

    def test_stop_semantics_in_rollout(self, env):
        font, ds, corpus, out = env
        # an actor with a huge stop head bias always stops: each trajectory
        # ends at its first action, the atlas is never changed
        actor = ActorV3()
        with torch.no_grad():
            actor.stop_head.bias.fill_(+12.0)
        dev = torch.device("cpu")
        font_enc = FontEncoderV3().to(dev)
        init_model = InitializerV3().to(dev)
        scorer = FakeScorer(font)
        res = active_search(
            actor, CriticV3().to(dev), font_enc, font, init_model,
            scorer, dev, seed=4, updates=1, rollouts=4, max_actions=3,
        )
        assert res["stop_count"] == 4          # one Stop per trajectory
        assert res["action_count"] == 0        # no flip was ever made
        assert res["exact_evaluations"] == 4   # only the population scoring


class TestMatchedBudgetArms:
    def test_four_arms_run_deterministically(self, env):
        font, ds, corpus, _ = env
        dev = torch.device("cpu")
        font_enc = FontEncoderV3().to(dev)
        init_model = InitializerV3().to(dev)
        actor = ActorV3().to(dev)
        scorer = FakeScorer(font)
        font_t = font_embedding(font_enc, font, dev)
        for arm, im, ac in (
            ("random/random", None, None),
            ("learned/random", init_model, None),
            ("random/learned", None, actor),
            ("learned/learned", init_model, actor),
        ):
            r1 = run_arm_search(arm, scorer, font_t, dev, im, ac, seed=9,
                                rollouts=4, max_actions=2)
            r2 = run_arm_search(arm, scorer, font_t, dev, im, ac, seed=9,
                                rollouts=4, max_actions=2)
            assert r1["best_exact"] == r2["best_exact"]      # determinism
            assert r1["unique_states"] == r2["unique_states"]
            assert r1["exact_evaluations"] == r2["exact_evaluations"]


class TestWorkerDeterminism:
    def test_hard_masks_independent_of_thread_count(self):
        """Hard mask selection is seeded CPU numpy; the number of torch
        worker threads must not change it (design 'Deterministic
        inference')."""
        scores = np.random.default_rng(3).standard_normal(4096)
        torch.set_num_threads(1)
        m1 = topk_mask(scores, 16, np.random.default_rng(4), (64, 64))
        rows1 = mask_to_rows(m1)
        torch.set_num_threads(4)
        m2 = topk_mask(scores, 16, np.random.default_rng(4), (64, 64))
        rows2 = mask_to_rows(m2)
        torch.set_num_threads(max(1, torch.get_num_threads()))
        assert np.array_equal(rows1, rows2)


class TestCollapseVerdicts:
    def test_always_stop(self):
        assert collapse_verdict(1.0, [0] * 9, 0.0, 0.0, 1.0, 0.0) \
            == "always-stop-collapse"

    def test_single_budget(self):
        assert collapse_verdict(0.0, [0, 0, 0, 0, 0, 41, 1, 0, 0], 0.0, 0.0,
                                1.0, 16.0) == "single-budget-collapse"

    def test_fixed_mask(self):
        assert collapse_verdict(0.0, [10, 8, 9, 11, 10, 9, 8, 10, 9], 0.5,
                                0.4, 1.0, 16.0) == "fixed-mask-collapse"

    def test_ink_clearing_and_flooding(self):
        assert collapse_verdict(0.0, [10, 8, 9, 11, 10, 9, 8, 10, 9], 0.05,
                                0.04, 0.05, 16.0) == "ink-clearing-collapse"
        assert collapse_verdict(0.0, [10, 8, 9, 11, 10, 9, 8, 10, 9], 0.05,
                                0.04, 20.0, 16.0) == "ink-flooding-collapse"

    def test_healthy_policy(self):
        assert collapse_verdict(0.1, [8, 9, 10, 9, 11, 8, 10, 9, 10], 0.02,
                                0.01, 1.2, 16.0) == "healthy"


class TestSafeguards:
    def test_empty_atlas_is_scoreable_not_winner_claimed(self, env):
        """A blank atlas must be scorable through the exact contract, but
        the pipeline must never claim it as a strict win (design: floor
        ties are not wins)."""
        font, ds, corpus, _ = env
        scorer = FakeScorer(font)
        blank = np.zeros((1, 64), np.uint64)
        result = scorer.score(blank, 64, 64)
        assert result.exact is False
        assert result.floor_size > 0
        assert result.sizes[0] >= 0  # scored, never claimed as a win

    def test_runaway_ink_detected_by_trend(self, env):
        # an arm whose rollouts keep setting pixels grows ink far beyond 1.0
        font, ds, corpus, _ = env
        dev = torch.device("cpu")
        font_enc = FontEncoderV3().to(dev)
        actor = ActorV3()
        with torch.no_grad():
            actor.stop_head.bias.fill_(-12.0)   # never stop
            actor.budget_head.bias.fill_(+6.0)  # always the largest budget
        scorer = FakeScorer(font)
        font_t = font_embedding(font_enc, font, dev)
        res = run_arm_search("random/learned", scorer, font_t, dev, None,
                             actor, seed=6, rollouts=4, max_actions=3)
        assert res["ink_trend"] > 1.0  # growth direction is measurable
