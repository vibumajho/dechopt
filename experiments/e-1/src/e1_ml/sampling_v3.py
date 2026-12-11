"""v3 discrete action sampling: categorical, Gumbel-Top-k, Stop, relaxed
Top-k, and deterministic hard inference.

Non-negotiables (design): an action is Stop or flip exactly k distinct
pixels (k in BUDGETS); zero flips are represented only by Stop; hard masks
are selected with seeded CPU operations so worker schedule and MPS
reduction order can never determine a mask.
"""

from __future__ import annotations

import numpy as np
import torch

#: Flip budgets of the actor's budget head.
BUDGETS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256)
#: Ink budgets of the initializer's budget head.
INK_BUDGETS: tuple[int, ...] = (64, 128, 256, 512, 1024, 1536, 2048, 3072)

_EPS = 1e-12


def gumbel_noise(shape: tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    """Standard Gumbel(0, 1) samples via inverse CDF, seeded CPU numpy."""
    u = rng.random(shape)
    return -np.log(-np.log(np.clip(u, _EPS, 1.0 - _EPS)))


def gumbel_topk_indices(scores: np.ndarray, k: int,
                        rng: np.random.Generator) -> np.ndarray:
    """Exactly ``k`` distinct indices: scores perturbed with independent
    Gumbel noise, sorted descending. Exact cardinality and no duplicates
    are structural (positions are distinct; argsort picks k of them)."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if not 1 <= k <= scores.size:
        raise ValueError(f"k={k} outside 1..{scores.size}")
    noisy = scores + gumbel_noise(scores.shape, rng)
    order = np.argsort(-noisy, kind="stable")
    return order[:k]


def topk_mask(scores: np.ndarray, k: int, rng: np.random.Generator,
              shape: tuple[int, int]) -> np.ndarray:
    """Hard binary (h, w) mask with exactly ``k`` True pixels."""
    idx = gumbel_topk_indices(scores, k, rng)
    mask = np.zeros(scores.size, dtype=bool)
    mask[idx] = True
    return mask.reshape(shape)


def sample_stop(stop_logit: float, rng: np.random.Generator) -> bool:
    """Two-way Gumbel choice between Stop and the flip branch (flip branch
    logit is 0): Stop wins when ``stop_logit + g_stop > g_flip``."""
    g = gumbel_noise((2,), rng)
    return bool(stop_logit + g[0] > g[1])


def sample_budget_class(budget_logits: np.ndarray,
                        rng: np.random.Generator) -> int:
    """Categorical budget via Gumbel argmax over the 9 logits (CPU)."""
    logits = np.asarray(budget_logits, dtype=np.float64).reshape(-1)
    if logits.size != len(BUDGETS):
        raise ValueError(f"expected {len(BUDGETS)} budget logits, got {logits.size}")
    noisy = logits + gumbel_noise(logits.shape, rng)
    return int(np.argmax(noisy))


def sample_ink_budget(ink_budget_logits: np.ndarray,
                      rng: np.random.Generator) -> int:
    """Initializer ink budget: categorical value from INK_BUDGETS."""
    logits = np.asarray(ink_budget_logits, dtype=np.float64).reshape(-1)
    if logits.size != len(INK_BUDGETS):
        raise ValueError(
            f"expected {len(INK_BUDGETS)} ink-budget logits, got {logits.size}"
        )
    return INK_BUDGETS[int(np.argmax(logits + gumbel_noise(logits.shape, rng)))]


def mask_to_rows(mask: np.ndarray) -> np.ndarray:
    """(h, w) bool -> (h,) uint64 LSB-first rows (bit x = 1 << x)."""
    h, w = mask.shape
    weights = (np.uint64(1) << np.arange(w, dtype=np.uint64)).astype(np.uint64)
    return (mask.astype(np.uint64) * weights).sum(axis=1, dtype=np.uint64)


def relaxed_topk(scores: torch.Tensor, k: int, tau: float,
                 generator: torch.Generator | None = None,
                 ) -> tuple[torch.Tensor, torch.Tensor]:
    """Straight-through relaxed Gumbel-Top-k ("Reparameterizable Subset
    Sampling via Continuous Relaxations").

    The ordering basis (scores + Gumbel noise) is computed on CPU in
    float64 with the seeded generator (design: sampling and Top-k on
    CPU), so the hard mask and threshold are deterministic and
    MPS-reduction-independent; the differentiable soft term is evaluated
    on the scores' device in its own dtype. Forward: the hard mask has
    EXACTLY ``k`` ones. Backward: gradients flow through the sigmoid
    relaxation around the k-th order statistic. Returns ``(y, hard)``
    where ``y`` equals ``hard`` in the forward pass but carries
    gradients."""
    flat = scores.reshape(scores.shape[0], -1)
    n = flat.shape[1]
    if not 1 <= k <= n:
        raise ValueError(f"k={k} outside 1..{n}")
    s64 = flat.detach().cpu().double()
    u = torch.rand(s64.shape, generator=generator,
                   dtype=torch.float64).clamp(_EPS, 1 - _EPS)
    g = -torch.log(-torch.log(u))
    vals64 = s64 + g
    top = vals64.topk(k, dim=-1)
    kth = top.values[:, -1:]                          # k-th largest (CPU f64)
    idx = top.indices                                 # exact-k, no duplicates
    kth_d = kth.to(device=flat.device, dtype=flat.dtype)
    soft = torch.sigmoid((flat - kth_d) / tau)
    hard = torch.zeros_like(soft)
    hard.scatter_(1, idx.to(flat.device), 1.0)
    y = hard.detach() - soft.detach() + soft          # forward: hard; grad: soft
    return y, hard


def plackett_luce_logprob(scores: torch.Tensor,
                          chosen: torch.Tensor) -> torch.Tensor:
    """Exact log-probability of a sampled ordered Top-k set under the
    Plackett-Luce distribution with Gumbel-Top-k sampling: sum over picks
    of log-softmax over the remaining candidates. ``chosen``: (B, k)
    indices in pick order (descending noisy score)."""
    b, n = scores.shape
    k = chosen.shape[1]
    mask = torch.zeros(b, n, dtype=torch.bool, device=scores.device)
    logprob = torch.zeros(b, dtype=scores.dtype, device=scores.device)
    for t in range(k):
        avail = ~mask
        neg_big = torch.finfo(scores.dtype).min
        masked = scores.masked_fill(~avail, neg_big)
        logp = torch.log_softmax(masked, dim=-1)
        pick = chosen[:, t]
        logprob = logprob + logp.gather(1, pick[:, None]).squeeze(1)
        mask.scatter_(1, pick[:, None], True)
    return logprob


def hard_actor_action(
    stop_logit: float,
    budget_logits: np.ndarray,
    flip_scores: np.ndarray,
    rng: np.random.Generator,
    shape: tuple[int, int] = (64, 64),
) -> tuple[bool, int, np.ndarray]:
    """Deterministic hard inference for one state: (stopped, k, mask).
    Stop ends the trajectory with an empty mask; otherwise exactly
    ``BUDGETS[k_class]`` distinct pixels flip. Never an empty non-Stop
    action (k >= 1 structurally)."""
    if sample_stop(stop_logit, rng):
        return True, 0, np.zeros(shape, dtype=bool)
    k_class = sample_budget_class(budget_logits, rng)
    k = BUDGETS[k_class]
    mask = topk_mask(flip_scores, k, rng, shape)
    return False, k, mask
