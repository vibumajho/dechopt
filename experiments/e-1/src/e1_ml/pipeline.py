"""End-to-end experiment pipeline: dataset, training, four-arm ablation.

Arm semantics (init/noise):
  * ``random/random``  — uniform random initial grids, iid random flips.
  * ``learned/random`` — InitModel-sampled initials, iid random flips.
  * ``random/learned`` — uniform random initials, NoiseModel flip probs.
  * ``learned/learned`` — both learned.

Budget shape: proxy exploration is large (vectorized numpy), exact
evaluation is bounded to a few hundred candidates scored in one or two
``--ml-score`` batches. Exact sizes always come from the scorer contract
(Rust CLI when available, clearly-labelled fake otherwise); model weights
live under ``target/e-1-ml/weights/`` as safetensors. The noise model
conditions only on the current atlas, the font embedding and a step/context
vector — never on the original initial state of a trajectory.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from .blobfont import font_features, load_raw_blob
from .gen import (
    NICHES,
    Rng,
    build_dataset,
    derive_seed,
    niche_of,
    pack_bits,
    random_grid,
    unpack_bits,
    unpack_rows,
)
from .mlformat import AtlasBatch
from .models import (
    InitModel,
    InitModelV2,
    NoiseModel,
    NoiseModelV2,
    cross_state_similarity_penalty,
    component_diversity_penalty,
    mixture_flip_mask,
    noise_collapse_penalty,
    pick_device,
    rows_to_bit_tensor,
    weighted_bce,
)
from .proxy import proxy_scores
from .results import minimal_doc, minimal_v2_doc, write_results
from .scorer import FakeScorer, RustScorer, Scorer

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_RAW = REPO_ROOT / "target" / "e-1" / "raw.bin"
DEFAULT_OUT = REPO_ROOT / "target" / "e-1-ml"

ARM_NAMES = ("random/random", "learned/random", "random/learned", "learned/learned")
EVAL_SEEDS = (101, 202, 303)
FRESH_STARTS = 4       # per arm per eval seed
HELDOUT_STARTS = 6     # per arm per eval seed, from held-out trajectory initials
STEPS_PER_START = 30
RANDOM_FLIP_PROB = 0.02
FINALISTS_PER_ARM = 64
BASELINE_ELITES = 16
BASELINE_HELDOUT_ELITES = 8
BASELINE_DONORS = 8

# Small budget for smoke runs / CI.
SMOKE = dict(
    donor_counts=(4, 16),
    random_initials=8,
    shift_initials=4,
    steps=12,
    init_steps=30,
    noise_steps=30,
    init_batch=32,
    noise_batch=16,
    eval_seeds=(101,),
    fresh_starts=2,
    heldout_starts=2,
    steps_per_start=4,
    finalists_per_arm=8,
)
# v2 models are heavier; smoke keeps the same coverage with fewer steps.
SMOKE_V2 = dict(
    SMOKE,
    init_steps=20,
    noise_steps=20,
    init_batch=16,
    noise_batch=8,
)
FULL = dict(
    donor_counts=(2, 4, 8, 16, 32, 64),
    random_initials=48,
    shift_initials=16,
    steps=180,
    init_steps=3000,
    noise_steps=4000,
    init_batch=64,
    noise_batch=64,
    eval_seeds=EVAL_SEEDS,
    fresh_starts=FRESH_STARTS,
    heldout_starts=HELDOUT_STARTS,
    steps_per_start=STEPS_PER_START,
    finalists_per_arm=FINALISTS_PER_ARM,
)
FULL_V2 = dict(
    FULL,
    init_steps=3000,
    noise_steps=4000,
)
# Exact-transition budget for v2 (bounded; train/validation disjoint).
EXACT_TRAIN_TRANSITIONS = 64
EXACT_VAL_TRANSITIONS = 32


def select_scorer(
    mode: str, glyph_rows: np.ndarray, *, explicit_binary: str | None = None
) -> tuple[Scorer, str]:
    """auto: real Rust CLI when found, else the clearly-labelled fake."""
    if mode == "fake":
        return FakeScorer(glyph_rows), "fake"
    found = RustScorer.discover(explicit_binary)
    if found is not None:
        return found, "rust"
    if mode == "rust":
        raise RuntimeError(
            "scorer mode is 'rust' but no working `e-1 --ml-score` binary was found "
            "(set E1_BIN or pass --e1-binary once the Rust CLI lands)"
        )
    return FakeScorer(glyph_rows), "fake"


def seed_vector(seed64: int, d_seed: int) -> np.ndarray:
    """Deterministic float feature vector in [-1, 1) from a 64-bit seed."""
    v = np.zeros(d_seed, dtype=np.float32)
    for k in range(min(4, d_seed)):
        v[k] = ((seed64 >> (16 * k)) & 0xFFFF) / 32768.0 - 1.0
    return v


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _context(src_rows: np.ndarray, height: int, width: int, step_frac: np.ndarray,
             flip_rate: float) -> np.ndarray:
    """Per-sample context: step fraction, ink fraction, depth fraction, and
    the flip budget (the dataset's mean flip rate per pixel)."""
    nonzero = src_rows != 0
    depth = np.where(
        nonzero.any(axis=1),
        src_rows.shape[1] - np.argmax(nonzero[:, ::-1], axis=1),
        0,
    ).astype(np.float64) / src_rows.shape[1]
    ink = np.bitwise_count(src_rows).sum(axis=1) / (src_rows.shape[1] * width)
    budget = np.full(len(src_rows), flip_rate, dtype=np.float64)
    return np.stack([step_frac, ink, depth, budget], axis=1).astype(np.float32)


def train_init_model(
    features: np.ndarray,
    dataset,
    *,
    steps: int,
    seed: int,
    device: torch.device,
    d_seed: int = 16,
    batch: int = 64,
    lr: float = 1e-3,
    max_targets: int = 12_000,
) -> tuple[InitModel, float]:
    """Train (font, seed) -> initial-atlas logits on training-trajectory
    states. Seed ``z`` for a state is derived deterministically from
    (trajectory, step), so seeds and targets stay consistently paired and
    the model learns a z-conditioned distribution of initial states."""
    torch.manual_seed(seed)
    width, height = dataset.width, dataset.height
    model = InitModel(features.shape[0], d_seed=d_seed, width=width, height=height)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    train_state_idx = np.flatnonzero(dataset.train_mask)
    if len(train_state_idx) > max_targets:
        stride = int(np.ceil(len(train_state_idx) / max_targets))
        train_state_idx = train_state_idx[::stride]
    targets = torch.from_numpy(
        unpack_rows(dataset.states[train_state_idx], width).astype(np.float32)
    )
    z_vectors = np.stack([
        seed_vector(
            derive_seed(seed, int(dataset.traj_of_state[i]), 0x1777,
                        int(dataset.step_of_state[i])),
            d_seed,
        )
        for i in train_state_idx
    ])

    font_t = torch.from_numpy(features[None, :]).to(device)
    rng = np.random.default_rng(seed)

    model.train()
    loss_val = float("nan")
    for _ in range(steps):
        pick = rng.integers(0, len(train_state_idx), size=batch)
        z_t = torch.from_numpy(z_vectors[pick]).to(device)
        y = targets[torch.from_numpy(pick)].to(device)  # CPU index, batch to device
        logits = model(font_t.expand(batch, -1), z_t)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_val = float(loss.detach())
    return model, loss_val


def train_noise_model(
    features: np.ndarray,
    dataset,
    *,
    steps: int,
    seed: int,
    device: torch.device,
    batch: int = 64,
    lr: float = 1e-3,
    max_pairs: int = 16_000,
    lambda_sparsity: float = 0.05,
    lambda_diversity: float = 0.5,
    diversity_floor: float = 0.01,
) -> tuple[NoiseModel, float, float]:
    """Train the flip-probability model on diverse state transitions with
    weighted BCE plus a sparsity penalty and an anti-fixed-mask hinge.

    The dataset's mean flip rate doubles as the model's flip-budget context,
    so the learned policy proposes roughly as many flips per step as the
    random baseline (comparable per-arm budgets)."""
    torch.manual_seed(seed)
    width, height = dataset.width, dataset.height
    model = NoiseModel(features.shape[0], width=width, height=height)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    pair_idx = np.flatnonzero(dataset.pair_train)
    if len(pair_idx) > max_pairs:
        stride = int(np.ceil(len(pair_idx) / max_pairs))
        pair_idx = pair_idx[::stride]

    flips = (dataset.pair_src[pair_idx] ^ dataset.pair_dst[pair_idx])
    flip_rate = float(
        np.bitwise_count(flips).sum() / (len(pair_idx) * height * width)
    )
    step_frac = dataset.pair_step[pair_idx].astype(np.float64) / max(
        int(dataset.pair_step.max()), 1
    )
    ctx_all = _context(dataset.pair_src[pair_idx], height, width, step_frac, flip_rate)

    src_bits = torch.from_numpy(
        unpack_rows(dataset.pair_src[pair_idx], width).astype(np.float32)
    )
    flip_bits = torch.from_numpy(unpack_rows(flips, width).astype(np.float32))
    font_t = torch.from_numpy(features[None, :]).to(device)
    ctx_t = torch.from_numpy(ctx_all)
    rng = np.random.default_rng(seed + 1)

    model.train()
    loss_val = float("nan")
    for _ in range(steps):
        pick = torch.from_numpy(rng.integers(0, len(pair_idx), size=batch))
        x = src_bits[pick].unsqueeze(1).to(device)  # (B, 1, H, W)
        y = flip_bits[pick].to(device)
        c = ctx_t[pick].to(device)
        logits = model(x, font_t.expand(batch, -1), c)
        bce, _ = weighted_bce(logits, y)
        probs = torch.sigmoid(logits)
        loss = (
            bce
            + lambda_sparsity * probs.mean()
            + lambda_diversity * noise_collapse_penalty(probs, diversity_floor)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_val = float(loss.detach())
    return model, loss_val, flip_rate


def save_weights(model: torch.nn.Module, path: Path) -> tuple[int, int]:
    """Save state_dict as safetensors (no pickle). Returns (params, bytes)."""
    state = {k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()}
    params = sum(v.numel() for v in state.values())
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, str(path))
    return params, path.stat().st_size


# ---------------------------------------------------------------------------
# v2 training: perturbations, budget jitter, exact-weighted transitions
# ---------------------------------------------------------------------------

def exact_weights(deltas: np.ndarray, scale: float = 8.0,
                  lo: float = 0.25, hi: float = 4.0) -> np.ndarray:
    """Sample weights from exact-size deltas (parent − child, positive =
    child strictly smaller): improvements upweight, degradations downweight,
    bounded so a handful of big deltas cannot dominate."""
    return np.clip(1.0 + np.asarray(deltas, dtype=np.float64) / scale, lo, hi)


def perturb_pair(src: np.ndarray, budget: float,
                 rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Counterfactual augmentation: build a fresh valid transition
    ``(src XOR aug, aug)`` with a small random mask of approximately
    ``budget`` density — the model cannot memorize a fixed mask for a
    memorized training state when half its inputs are synthesized. ``src``
    is treated as a bool matrix; both returns are bool."""
    src_bool = src.astype(bool)
    h, w = src_bool.shape
    aug = np.zeros((h, w), dtype=bool)
    n = int(rng.poisson(max(budget * h * w, 1.0)))
    n = min(max(n, 1), int(4 * budget * h * w) + 4)
    ys = rng.integers(0, h, size=n)
    xs = rng.integers(0, w, size=n)
    aug[ys, xs] = True
    return np.ascontiguousarray(src_bool ^ aug), aug


def train_init_model_v2(
    features: np.ndarray,
    dataset,
    *,
    steps: int,
    seed: int,
    device: torch.device,
    d_seed: int = 16,
    batch: int = 64,
    lr: float = 1e-3,
    max_targets: int = 12_000,
) -> tuple[InitModelV2, float]:
    """Spatial-decoder initializer; same (font, derived seed) -> target
    pairing as v1 so seeds stay consistent and diverse."""
    torch.manual_seed(seed)
    width, height = dataset.width, dataset.height
    model = InitModelV2(features.shape[0], d_seed=d_seed, width=width, height=height)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    train_state_idx = np.flatnonzero(dataset.train_mask)
    if len(train_state_idx) > max_targets:
        stride = int(np.ceil(len(train_state_idx) / max_targets))
        train_state_idx = train_state_idx[::stride]
    targets = torch.from_numpy(
        unpack_rows(dataset.states[train_state_idx], width).astype(np.float32)
    )
    z_vectors = np.stack([
        seed_vector(
            derive_seed(seed, int(dataset.traj_of_state[i]), 0x1777,
                        int(dataset.step_of_state[i])),
            d_seed,
        )
        for i in train_state_idx
    ])
    font_t = torch.from_numpy(features[None, :]).to(device)
    rng = np.random.default_rng(seed)

    model.train()
    loss_val = float("nan")
    for _ in range(steps):
        pick = rng.integers(0, len(train_state_idx), size=batch)
        z_t = torch.from_numpy(z_vectors[pick]).to(device)
        y = targets[torch.from_numpy(pick)].to(device)
        logits = model(font_t.expand(batch, -1), z_t)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_val = float(loss.detach())
    return model, loss_val


def train_noise_model_v2(
    features: np.ndarray,
    dataset,
    *,
    steps: int,
    seed: int,
    device: torch.device,
    batch: int = 64,
    lr: float = 1e-3,
    max_pairs: int = 16_000,
    lambda_sparsity: float = 0.02,
    lambda_cross: float = 1.0,
    lambda_component: float = 0.2,
    cross_tau: float = 0.05,
    component_tau: float = 0.1,
    perturb_prob: float = 0.5,
    budget_jitter: bool = True,
    exact_train: dict | None = None,
    rng_sample: np.random.Generator | None = None,
) -> tuple[NoiseModelV2, float, float]:
    """Train the conditional mixture noise policy.

    Collapse countermeasures: counterfactual state perturbations (fresh
    synthesized transitions), flip-budget jitter, an explicit
    differentiable cross-state soft-Jaccard penalty and a within-sample
    component-diversity penalty. When ``exact_train`` supplies exact-size
    deltas for a bounded set of *training* transitions, per-sample weights
    upweight transitions whose flips exactly improved the size (validation
    transitions stay disjoint; see :func:`collect_exact_transitions`).
    """
    torch.manual_seed(seed)
    width, height = dataset.width, dataset.height
    model = NoiseModelV2(features.shape[0], width=width, height=height)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    pair_idx = np.flatnonzero(dataset.pair_train)
    if len(pair_idx) > max_pairs:
        stride = int(np.ceil(len(pair_idx) / max_pairs))
        pair_idx = pair_idx[::stride]

    flips = (dataset.pair_src[pair_idx] ^ dataset.pair_dst[pair_idx])
    flip_rate = float(
        np.bitwise_count(flips).sum() / (len(pair_idx) * height * width)
    )
    step_frac = dataset.pair_step[pair_idx].astype(np.float64) / max(
        int(dataset.pair_step.max()), 1
    )
    ctx_all = _context(dataset.pair_src[pair_idx], height, width, step_frac, flip_rate)

    weights = np.ones(len(pair_idx), dtype=np.float64)
    if exact_train is not None:
        # Only the *train* split of the exact-scored transitions may weight
        # training; the validation split stays untouched (disjoint by
        # construction in collect_exact_transitions).
        pos_of = {int(p): i for i, p in enumerate(exact_train["train_pair_idx"])}
        for i, p in enumerate(pair_idx):
            if int(p) in pos_of:
                weights[i] = exact_weights(np.array(
                    [exact_train["train_deltas"][pos_of[int(p)]]]
                ))[0]

    src_bits_all = unpack_rows(dataset.pair_src[pair_idx], width).astype(np.float32)
    flip_bits_all = unpack_rows(flips, width).astype(np.float32)
    font_t = torch.from_numpy(features[None, :]).to(device)
    sample_rng = rng_sample if rng_sample is not None else np.random.default_rng(seed + 2)

    model.train()
    loss_val = float("nan")
    for _ in range(steps):
        pick = sample_rng.integers(0, len(pair_idx), size=batch)
        x_np = np.empty((batch, height, width), np.float32)
        y_np = np.empty((batch, height, width), np.float32)
        ctx_np = ctx_all[pick].copy()
        w_np = weights[pick].copy()
        for j, i in enumerate(pick):
            s = src_bits_all[i]
            m = flip_bits_all[i]
            if sample_rng.random() < perturb_prob:
                s, m = perturb_pair(s, flip_rate, sample_rng)
            x_np[j] = s
            y_np[j] = m
            if budget_jitter:
                ctx_np[j, 3] *= sample_rng.uniform(0.3, 3.0)
        x = torch.from_numpy(x_np).unsqueeze(1).to(device)
        y = torch.from_numpy(y_np).to(device)
        c = torch.from_numpy(ctx_np.astype(np.float32)).to(device)
        w = torch.from_numpy(w_np.astype(np.float32)).to(device)

        mix_logits, comp_logits = model(x, font_t.expand(batch, -1), c)
        marg = model.marginal(mix_logits, comp_logits)
        # Weighted BCE against the mixture-marginal probability, then
        # per-sample exact-derived weights.
        safe = marg.clamp(1e-4, 1.0 - 1e-4)
        pos = y.sum()
        pw = float(((y.numel() - pos) / pos).clamp(min=1.0, max=64.0)) if pos > 0 else 1.0
        bce_map = torch.nn.functional.binary_cross_entropy(safe, y, reduction="none")
        per_pixel = safe.new_tensor(pw) * bce_map
        per_sample = per_pixel.mean(dim=(1, 2))
        bce = (per_sample * w).mean()
        loss = (
            bce
            + lambda_sparsity * marg.mean()
            + lambda_cross * cross_state_similarity_penalty(marg, tau=cross_tau)
            + lambda_component * component_diversity_penalty(
                torch.sigmoid(comp_logits), tau=component_tau
            )
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_val = float(loss.detach())
    return model, loss_val, flip_rate


def _train_init(features, dataset, *, steps, seed, device, batch, arch):
    """Dispatch the initializer trainer by architecture generation."""
    trainer = train_init_model_v2 if arch == "v2" else train_init_model
    return trainer(features, dataset, steps=steps, seed=seed, device=device,
                   batch=batch)


def validate_exact_transitions(
    noise_model, dataset, exact: dict, features: np.ndarray,
    device: torch.device, *, seed: int,
) -> dict:
    """Post-training check on the *held-out* exact transitions: is the
    policy's predicted flip likelihood higher on transitions that exactly
    improved the size than on those that degraded it? With a few dozen
    scored transitions this is directional evidence only."""
    width, height = dataset.width, dataset.height
    val_idx = exact["val_pair_idx"]
    deltas = exact["val_deltas"]
    if len(val_idx) == 0:
        return {"mean_p_improved": 0.0, "mean_p_degraded": 0.0}
    from .models import NoiseModelV2

    step_frac = dataset.pair_step[val_idx].astype(np.float64) / max(
        int(dataset.pair_step.max()), 1
    )
    flip_rate = float(
        np.bitwise_count(dataset.pair_src[val_idx] ^ dataset.pair_dst[val_idx]).sum()
        / (len(val_idx) * height * width)
    )
    ctx = _context(dataset.pair_src[val_idx], height, width, step_frac, flip_rate)
    x = torch.from_numpy(
        unpack_rows(dataset.pair_src[val_idx], width).astype(np.float32)
    ).unsqueeze(1).to(device)
    font_t = torch.from_numpy(features[None, :]).to(device)
    c = torch.from_numpy(ctx.astype(np.float32)).to(device)
    noise_model.eval()
    with torch.no_grad():
        if isinstance(noise_model, NoiseModelV2):
            mix, comp = noise_model(x, font_t.expand(len(val_idx), -1), c)
            p = noise_model.marginal(mix, comp)
        else:
            logits = noise_model(x, font_t.expand(len(val_idx), -1), c)
            p = torch.sigmoid(logits)
    p_flip = (p * torch.from_numpy(
        unpack_rows(dataset.pair_src[val_idx] ^ dataset.pair_dst[val_idx], width)
        .astype(np.float32)
    ).to(device)).mean(dim=(1, 2)).detach().cpu().numpy()
    improved = deltas > 0
    return {
        "mean_p_improved": float(p_flip[improved].mean()) if improved.any() else 0.0,
        "mean_p_degraded": float(p_flip[~improved].mean()) if (~improved).any() else 0.0,
    }


def collect_exact_transitions(
    dataset, scorer: Scorer, *, n_train: int = 64, n_val: int = 32, seed: int,
) -> dict:
    """Exact-score a bounded, disjoint set of transitions with the release
    Rust CLI: one batch holds every parent and child. ``n_train`` deltas
    weight training; the remaining ``n_val`` stay untouched for validation."""
    train_idx_all = np.flatnonzero(dataset.pair_train)
    rng = np.random.default_rng(seed + 4)
    n = min(n_train + n_val, len(train_idx_all))
    pick = np.sort(rng.choice(train_idx_all, size=n, replace=False))
    parents = dataset.pair_src[pick]
    children = dataset.pair_dst[pick]

    t0 = time.perf_counter()
    batch = AtlasBatch(
        width=dataset.width, height=dataset.height,
        rows=np.concatenate([parents, children], axis=0).astype(np.uint64),
    )
    result = scorer.score(batch.rows, batch.width, batch.height)
    seconds = time.perf_counter() - t0
    sizes = result.sizes
    n_t = min(n_train, n)
    deltas = sizes[:n] - sizes[n:2 * n]  # parent − child; positive = better
    return {
        "pair_idx": pick,
        "deltas": deltas,
        "train_pair_idx": pick[:n_t],
        "train_deltas": deltas[:n_t],
        "val_pair_idx": pick[n_t:],
        "val_deltas": deltas[n_t:],
        "train_improved": int((deltas[:n_t] > 0).sum()),
        "val_improved": int((deltas[n_t:] > 0).sum()),
        "exact": bool(result.exact),
        "seconds": seconds,
    }


# ---------------------------------------------------------------------------
# Candidate generation for the four arms
# ---------------------------------------------------------------------------

def initial_state(
    arm: str, eval_seed: int, start: int, width: int, height: int,
    features: np.ndarray, device: torch.device,
    init_model, seed: int,
) -> np.ndarray:
    """One fresh starting grid for an arm (deterministic per seed)."""
    if arm.startswith("random"):
        dens = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)
        rng = Rng(derive_seed(seed, eval_seed, 0xA11, start))
        return random_grid(rng, width, height, dens[start % len(dens)])
    assert init_model is not None
    init_model.eval()
    seed64 = derive_seed(seed + 1, eval_seed, 0x1777, start)
    z = torch.from_numpy(seed_vector(seed64, init_model.d_seed)[None, :]).to(device)
    font_t = torch.from_numpy(features[None, :]).to(device)
    with torch.no_grad():
        logits = init_model(font_t, z)
        if start % 2 == 0:
            bits = (logits > 0).detach().cpu().numpy()
        else:
            # Stochastic sampling for distributional diversity; the
            # generator lives on CPU so sampling is device-independent.
            probs = torch.sigmoid(logits / 1.5).detach().cpu()
            gen = torch.Generator(device="cpu").manual_seed(int(seed64 & 0x7FFF_FFFF))
            bits = torch.bernoulli(probs, generator=gen).numpy() > 0.5
    weights = (np.uint64(1) << np.arange(width, dtype=np.uint64)).astype(np.uint64)
    return (bits[0].astype(np.uint64) * weights).sum(axis=1, dtype=np.uint64)


def flip_probabilities(
    arm: str,
    rows: np.ndarray,
    step: int,
    total_steps: int,
    width: int,
    height: int,
    noise_model: NoiseModel | None,
    features: np.ndarray,
    device: torch.device,
    flip_rate: float,
) -> np.ndarray:
    """Per-pixel flip probabilities for one state (CPU numpy)."""
    if arm.endswith("/random"):
        return np.full((height, width), RANDOM_FLIP_PROB, dtype=np.float32)
    assert noise_model is not None, "learned-noise arm needs a noise model"
    ink = float(np.bitwise_count(rows.astype(np.uint64)).sum()) / (height * width)
    nonzero = rows != 0
    depth = (height - int(np.argmax(nonzero[::-1]))) if nonzero.any() else 0
    ctx = np.array(
        [[step / max(total_steps, 1), ink, depth / height, flip_rate]], dtype=np.float32
    )
    x = rows_to_bit_tensor(rows[None, :], width, device)
    font_t = torch.from_numpy(features[None, :]).to(device)
    c = torch.from_numpy(ctx).to(device)
    noise_model.eval()
    with torch.no_grad():
        logits = noise_model(x, font_t, c)
    return torch.sigmoid(logits)[0].detach().cpu().numpy()


def flip_mask_for_step(
    arm: str,
    rows: np.ndarray,
    step: int,
    total_steps: int,
    width: int,
    height: int,
    noise_model,
    features: np.ndarray,
    device: torch.device,
    flip_rate: float,
    rng: np.random.Generator,
    arch: str,
) -> tuple[np.ndarray, float]:
    """One (mask, mean flip probability) draw for the arm's noise policy.

    ``random`` arms: iid Bernoulli at RANDOM_FLIP_PROB. ``learned`` arms on
    arch ``v1``: Bernoulli over the marginal flip probability. ``learned``
    arms on arch ``v2``: mixture policy — component ~ Categorical(pi),
    flips ~ Bernoulli(sigma(component logits)) — binary XOR flips either
    way. Deterministic given ``rng``."""
    if arm.endswith("/random"):
        return (
            rng.random((height, width)).astype(np.float32) < RANDOM_FLIP_PROB,
            RANDOM_FLIP_PROB,
        )
    assert noise_model is not None, "learned-noise arm needs a noise model"
    if arch == "v2":
        ink = float(np.bitwise_count(rows.astype(np.uint64)).sum()) / (height * width)
        nonzero = rows != 0
        depth = (height - int(np.argmax(nonzero[::-1]))) if nonzero.any() else 0
        ctx = np.array(
            [step / max(total_steps, 1), ink, depth / height, flip_rate],
            dtype=np.float32,
        )
        return mixture_flip_mask(noise_model, rows, width, height, features,
                                 device, ctx, rng)
    probs = flip_probabilities(
        arm, rows, step, total_steps, width, height,
        noise_model, features, device, flip_rate,
    )
    return rng.random((height, width)).astype(np.float32) < probs, float(probs.mean())


def run_arm(
    arm: str,
    dataset,
    features: np.ndarray,
    device: torch.device,
    init_model,
    noise_model,
    flip_rate: float,
    *,
    seed: int,
    eval_seeds,
    fresh_starts: int,
    heldout_starts: int,
    steps_per_start: int,
    arch: str = "v1",
    max_masks: int = 64,
) -> dict:
    """Generate candidate states for one arm and collect noise metrics.

    Held-out starts exercise the noise policy from states never seen in
    training (their states still count as arm candidates)."""
    width, height = dataset.width, dataset.height
    visited: list[np.ndarray] = []
    flip_masks: list[np.ndarray] = []
    flip_clear = 0
    flip_total = 0
    heldout_initials = [
        dataset.states[i]
        for i in np.flatnonzero(~dataset.train_mask & (dataset.step_of_state == 0))
    ]

    for eval_seed in eval_seeds:
        for start in range(fresh_starts + heldout_starts):
            if start < fresh_starts:
                cur = initial_state(arm, eval_seed, start, width, height,
                                    features, device, init_model, seed)
            else:
                idx = (eval_seed + start) % len(heldout_initials)
                cur = np.array(heldout_initials[idx], dtype=np.uint64)
            visited.append(np.array(cur, dtype=np.uint64))
            for step in range(1, steps_per_start + 1):
                draws = np.random.default_rng(
                    derive_seed(seed, eval_seed, start, (0xF111 << 8) + step)
                )
                mask, p_mean = flip_mask_for_step(
                    arm, cur, step, steps_per_start, width, height,
                    noise_model, features, device, flip_rate, draws, arch,
                )
                if len(flip_masks) < max_masks:
                    flip_masks.append(mask)
                bits = unpack_bits(cur, width)
                flip_clear += int((bits & mask).sum())
                flip_total += int(mask.sum())
                cur = pack_bits(bits ^ mask)
                visited.append(np.array(cur, dtype=np.uint64))

    states = np.stack(visited).astype(np.uint64)
    scores = proxy_scores(states, width, dataset.demand)
    seen: set[bytes] = set()
    uniq_states: list[np.ndarray] = []
    uniq_scores: list[int] = []
    for s, sc in zip(states, scores):
        key = np.ascontiguousarray(s, dtype="<u8").tobytes()
        if key not in seen:
            seen.add(key)
            uniq_states.append(s)
            uniq_scores.append(int(sc))

    return {
        "states": uniq_states,
        "scores": uniq_scores,
        "noise_mean_flip_prob": float(np.mean([m.mean() for m in flip_masks]))
        if flip_masks else 0.0,
        "noise_pairwise_jaccard": mean_pairwise_jaccard(flip_masks),
        "noise_clear_fraction": (flip_clear / flip_total) if flip_total else 0.0,
    }


def mean_pairwise_jaccard(masks: list[np.ndarray]) -> float:
    if len(masks) < 2:
        return 0.0
    flat = [m.reshape(-1) for m in masks]
    total = 0.0
    pairs = 0
    for i in range(len(flat)):
        for j in range(i + 1, len(flat)):
            inter = int((flat[i] & flat[j]).sum())
            union = int((flat[i] | flat[j]).sum())
            total += (inter / union) if union else 1.0
            pairs += 1
    return total / pairs


def select_finalists(
    states: list[np.ndarray], scores: list[int], width: int, per_arm: int
) -> tuple[list[np.ndarray], list[int]]:
    """Niche-stratified top selection by proxy: finalists spread across
    (depth band x density quartile) topologies, not just the best basin."""
    order = np.argsort(np.asarray(scores))[::-1]
    quota = (per_arm + NICHES - 1) // NICHES
    buckets: list[list[int]] = [[] for _ in range(NICHES)]
    for idx in order:
        n = niche_of(states[idx], width)
        if len(buckets[n]) < quota:
            buckets[n].append(int(idx))
    keep = [i for b in buckets for i in b][:per_arm]
    return [states[i] for i in keep], [scores[i] for i in keep]


# ---------------------------------------------------------------------------
# Collapse check on held-out states
# ---------------------------------------------------------------------------

def collapse_check(
    dataset, features: np.ndarray, device: torch.device,
    noise_model, flip_rate: float, *,
    seed: int, n_states: int = 48, steps: int = 10,
    arch: str = "v1", samples: int = 4,
) -> dict:
    """Does the learned noise policy collapse to a fixed mask or to just
    clearing pixels? Measured on held-out trajectory initial states.

    v2 additionally draws ``samples`` independent masks per state and
    reports within-state across-sample Jaccard alongside the v1-comparable
    across-state Jaccard (sample 0 per state)."""
    width, height = dataset.width, dataset.height
    heldout_initials = [
        dataset.states[i]
        for i in np.flatnonzero(~dataset.train_mask & (dataset.step_of_state == 0))
    ][:n_states]
    if len(heldout_initials) < n_states:
        extra = [
            random_grid(Rng(derive_seed(seed, 9, 0xCA7, i)), width, height,
                        0.05 + 0.01 * i)
            for i in range(n_states - len(heldout_initials))
        ]
        heldout_initials = heldout_initials + extra

    rng = np.random.default_rng(seed)
    masks: list[np.ndarray] = []
    per_state_samples: list[list[np.ndarray]] = []
    mean_probs: list[float] = []
    clear = 0
    total = 0
    ink_start = 0
    ink_final = 0
    for s in heldout_initials:
        cur = np.array(s, dtype=np.uint64)
        ink_start += int(np.bitwise_count(cur).sum())
        state_samples: list[np.ndarray] = []
        for step in range(1, steps + 1):
            arm = "x/learned" if noise_model is not None else "x/random"
            draws = np.random.default_rng(derive_seed(seed, 0xDD, int(s[0]), step))
            if arch == "v2" and samples > 1:
                # independent draws from the mixture for this step
                step_masks = []
                for k in range(samples):
                    draw_k = np.random.default_rng(
                        derive_seed(seed, 0xDD, int(s[0]), step * samples + k)
                    )
                    mask, p_mean = flip_mask_for_step(
                        arm, cur, step, steps, width, height,
                        noise_model, features, device, flip_rate, draw_k, arch,
                    )
                    step_masks.append(mask)
                    mean_probs.append(p_mean)
            else:
                mask, p_mean = flip_mask_for_step(
                    arm, cur, step, steps, width, height,
                    noise_model, features, device, flip_rate, draws, arch,
                )
                step_masks = [mask]
                mean_probs.append(p_mean)
            mask = step_masks[0]
            masks.append(mask)
            state_samples.append(mask)
            for m in step_masks:
                clear += int((unpack_bits(cur, width) & m).sum())
                total += int(m.sum())
            bits = unpack_bits(cur, width)
            cur = pack_bits(bits ^ mask)
        per_state_samples.append(state_samples)
        ink_final += int(np.bitwise_count(cur).sum())

    random_masks = [
        np.random.default_rng(seed + i).random((height, width)) < RANDOM_FLIP_PROB
        for i in range(min(32, len(masks)))
    ]
    jacc = mean_pairwise_jaccard(masks)
    rand_jacc = mean_pairwise_jaccard(random_masks)
    mean_p = float(np.mean(mean_probs)) if mean_probs else 0.0
    clear_frac = (clear / total) if total else 0.0
    trend = (ink_final / ink_start) if ink_start else 1.0

    if len(masks) >= 2 and jacc > 4 * max(rand_jacc, 1e-6) and jacc > 0.2:
        verdict = "fixed-mask-collapse"
    elif mean_p > 0.45 and trend < 0.25:
        verdict = "clearing-collapse"
    else:
        verdict = "healthy"
    out = {
        "heldout_states": len(heldout_initials),
        "mean_flip_prob": mean_p,
        "mean_pairwise_jaccard": jacc,
        "random_mask_mean_jaccard": rand_jacc,
        "clear_fraction": clear_frac,
        "ink_trend_final_vs_start": trend,
        "verdict": verdict,
    }
    if arch == "v2" and samples > 1:
        within = [
            mean_pairwise_jaccard(step_masks)
            for step_masks in per_state_samples
            if len(step_masks) > 1
        ]
        out["within_state_sample_jaccard"] = float(np.mean(within)) if within else 0.0
        out["samples_per_state"] = samples
    return out


def resolve_training_device(
    build: "callable", exemplar: "callable", requested: torch.device
) -> tuple[torch.device, "object"]:
    """Build on ``requested``, run one tiny forward, and fall back to CPU
    when MPS rejects an operation (small correct fallback; the
    architecture is never dropped). ``build(device)`` returns the models
    container; ``exemplar(models)`` runs the dummy forward."""
    try:
        models = build(requested)
        exemplar(models)
        return requested, models
    except RuntimeError as e:
        if "mps" in str(e).lower() or "metal" in str(e).lower():
            cpu = torch.device("cpu")
            models = build(cpu)
            exemplar(models)
            return cpu, models
        raise


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_pipeline(
    raw_bin: Path = DEFAULT_RAW,
    out_dir: Path = DEFAULT_OUT,
    *,
    scorer_mode: str = "auto",
    e1_binary: str | None = None,
    device: str = "auto",
    seed: int = 20261212,
    budget: str = "full",
    arch: str = "v1",
    quiet: bool = False,
) -> dict:
    """Run the whole experiment; returns the validated result document.

    ``arch`` selects the model generation: ``v1`` (flat MLP + 3-conv noise)
    or ``v2`` (spatial decoder initializer + conditional dilated residual
    U-Net with a mixture policy, perturbation/budget-jitter training,
    explicit anti-collapse losses and bounded exact-weighted transitions).
    v2 writes ``results-v2.json`` and ``weights/{init,noise}-v2.safetensors``.
    """
    if arch not in ("v1", "v2"):
        raise ValueError(f"unknown arch {arch!r}")
    t0 = time.perf_counter()
    cfg = (SMOKE if budget == "smoke" else FULL) if arch == "v1" else (
        SMOKE_V2 if budget == "smoke" else FULL_V2
    )
    out_dir = Path(out_dir)
    suffix = "" if arch == "v1" else "-v2"
    weights_dir = out_dir / "weights"
    results_path = out_dir / f"results{suffix}.json"
    eval_seeds = list(cfg["eval_seeds"])

    def say(*a) -> None:
        if not quiet:
            print(*a)

    font = load_raw_blob(raw_bin)
    features = font_features(font.glyph_rows)
    say(f"font: {font.count} glyphs from {raw_bin.name} (fnv {font.fnv:#010x})")

    scorer, scorer_mode_used = select_scorer(
        scorer_mode, font.glyph_rows, explicit_binary=e1_binary
    )
    say(f"scorer: {scorer_mode_used} ({scorer.name})")

    dev = pick_device(device)
    say(f"device: {dev}")

    # ---- dataset ----------------------------------------------------------
    dataset = build_dataset(
        font.glyph_rows,
        width=64,
        height=64,
        donor_counts=cfg["donor_counts"],
        random_initials=cfg["random_initials"],
        shift_initials=cfg["shift_initials"],
        steps=cfg["steps"],
        seed=seed,
    )
    say(
        f"dataset: {len(dataset.initials)} initials, {len(dataset.states)} states, "
        f"{len(dataset.pair_src)} pairs ({int(dataset.pair_train.sum())} train), "
        f"elites {len(dataset.elite)}/{len(dataset.heldout_elite)}"
    )

    # ---- training ---------------------------------------------------------
    t_train = time.perf_counter()
    if arch == "v2":
        # MPS fallback: build on the requested device, probe one tiny
        # forward, drop to CPU if an op is unsupported (architecture is
        # never dropped, only the device).
        def build_models(dev: torch.device):
            im = InitModelV2(features.shape[0])
            nm = NoiseModelV2(features.shape[0])
            return im.to(dev), nm.to(dev)

        try:
            init_model, noise_model = build_models(dev)
            with torch.no_grad():
                probe_in = torch.rand(2, 1, 64, 64, device=dev)
                probe_font = torch.randn(2, features.shape[0], device=dev)
                probe_ctx = torch.rand(2, 4, device=dev)
                noise_model(probe_in, probe_font, probe_ctx)
                init_model(torch.randn(2, features.shape[0], device=dev),
                           torch.randn(2, init_model.d_seed, device=dev))
        except RuntimeError as e:
            if "mps" in str(e).lower() or "metal" in str(e).lower():
                say(f"device: MPS rejected a v2 op ({str(e).splitlines()[-1][:80]}); "
                    "falling back to CPU")
                dev = torch.device("cpu")
                init_model, noise_model = build_models(dev)
            else:
                raise
        init_model, init_loss = _train_init(
            features, dataset, steps=cfg["init_steps"], seed=seed, device=dev,
            batch=cfg["init_batch"], arch=arch,
        )
        exact = collect_exact_transitions(
            dataset, scorer,
            n_train=EXACT_TRAIN_TRANSITIONS, n_val=EXACT_VAL_TRANSITIONS,
            seed=seed,
        )
        say(
            f"exact transitions: {exact['train_improved']}/{len(exact['train_deltas'])} "
            f"train improved, {exact['val_improved']}/{len(exact['val_deltas'])} "
            f"val improved (exact={exact['exact']}), {exact['seconds']:.1f}s"
        )
        noise_model, noise_loss, flip_rate = train_noise_model_v2(
            features, dataset, steps=cfg["noise_steps"], seed=seed, device=dev,
            batch=cfg["noise_batch"], exact_train=exact,
        )
        val_metrics = validate_exact_transitions(
            noise_model, dataset, exact, features, dev, seed=seed
        )
        say(
            "exact validation: mean p on improved transitions "
            f"{val_metrics['mean_p_improved']:.4f} vs degraded "
            f"{val_metrics['mean_p_degraded']:.4f}"
        )
    else:
        init_model, init_loss = _train_init(
            features, dataset, steps=cfg["init_steps"], seed=seed, device=dev,
            batch=cfg["init_batch"], arch=arch,
        )
        noise_model, noise_loss, flip_rate = train_noise_model(
            features, dataset, steps=cfg["noise_steps"], seed=seed, device=dev,
            batch=cfg["noise_batch"],
        )
        exact = None
        val_metrics = None
    train_seconds = time.perf_counter() - t_train
    init_params, init_bytes = save_weights(
        init_model, weights_dir / f"init{suffix}.safetensors"
    )
    noise_params, noise_bytes = save_weights(
        noise_model, weights_dir / f"noise{suffix}.safetensors"
    )
    say(
        f"training: init loss {init_loss:.4f}, noise loss {noise_loss:.4f}, "
        f"flip rate {flip_rate:.5f}, {train_seconds:.1f}s"
    )

    # ---- four-arm search (proxy only) --------------------------------------
    arms: dict[str, dict] = {}
    per_arm_finalists: dict[str, tuple[list, list]] = {}
    proxy_state_count = 0
    for arm in ARM_NAMES:
        res = run_arm(
            arm, dataset, features, dev,
            init_model if arm.startswith("learned") else None,
            noise_model if arm.endswith("learned") else None,
            flip_rate,
            seed=seed,
            eval_seeds=eval_seeds,
            fresh_starts=cfg["fresh_starts"],
            heldout_starts=cfg["heldout_starts"],
            steps_per_start=cfg["steps_per_start"],
            arch=arch,
        )
        finalists, f_scores = select_finalists(
            res["states"], res["scores"], dataset.width, cfg["finalists_per_arm"]
        )
        per_arm_finalists[arm] = (finalists, f_scores)
        arms[arm] = {
            "best_exact_size": 0,
            "best_nonfloor_exact_size": -1,
            "best_proxy": max(res["scores"]) if res["scores"] else 0,
            "proxy_candidates": len(res["states"]),
            "finalists": len(finalists),
            "eval_seeds": eval_seeds,
            "delta_vs_floor": 0,
            "noise_mean_flip_prob": res["noise_mean_flip_prob"],
            "noise_pairwise_jaccard": res["noise_pairwise_jaccard"],
            "noise_clear_fraction": res["noise_clear_fraction"],
            "noise_fixed_mask_similarity": res["noise_pairwise_jaccard"],
        }
        proxy_state_count += len(res["states"])
        say(
            f"arm {arm}: {len(res['states'])} unique states, best proxy "
            f"{arms[arm]['best_proxy']}, finalists {len(finalists)}"
        )

    # ---- baselines + bounded exact evaluation ------------------------------
    def by_proxy(grids: list[np.ndarray]) -> list[np.ndarray]:
        return [g for _, g in sorted(
            zip((int(proxy_scores(g, dataset.width, dataset.demand)) for g in grids),
                grids),
            key=lambda t: -t[0],
        )]

    baselines: list[np.ndarray] = []
    baselines.extend(by_proxy(dataset.elite.grids())[:BASELINE_ELITES])
    baselines.extend(by_proxy(dataset.heldout_elite.grids())[:BASELINE_HELDOUT_ELITES])
    baselines.extend([g for g in dataset.initials if g.any()][:BASELINE_DONORS])

    exact_batch: list[np.ndarray] = []
    exact_meta: list[tuple[str, int]] = []
    seen: set[bytes] = set()

    def push(grid: np.ndarray, source: str, idx: int) -> None:
        key = np.ascontiguousarray(grid, dtype="<u8").tobytes()
        if key in seen:
            return
        seen.add(key)
        exact_batch.append(np.array(grid, dtype=np.uint64))
        exact_meta.append((source, idx))

    for arm in ARM_NAMES:
        for i, g in enumerate(per_arm_finalists[arm][0]):
            push(g, arm, i)
    for i, g in enumerate(baselines):
        push(g, "baseline", i)

    t_exact = time.perf_counter()
    batch = AtlasBatch(
        width=dataset.width,
        height=dataset.height,
        rows=np.stack(exact_batch).astype(np.uint64),
    )
    result = scorer.score(batch.rows, batch.width, batch.height)
    exact_seconds = time.perf_counter() - t_exact
    say(
        f"exact evaluation: {len(exact_batch)} candidates, floor "
        f"{result.floor_size}, best exact {int(result.sizes.min())}, "
        f"exact={result.exact}, {exact_seconds:.1f}s"
    )

    sizes = result.sizes
    for arm in ARM_NAMES:
        idxs = [i for i, (src, _) in enumerate(exact_meta) if src == arm]
        best = int(sizes[idxs].min()) if idxs else int(result.floor_size)
        arms[arm]["best_exact_size"] = best
        arms[arm]["delta_vs_floor"] = int(result.floor_size) - best
        nonfloor = [int(sizes[i]) for i in idxs if sizes[i] < result.floor_size]
        arms[arm]["best_nonfloor_exact_size"] = min(nonfloor) if nonfloor else -1

    baseline_idx = [i for i, (src, _) in enumerate(exact_meta) if src == "baseline"]
    baseline_best = int(sizes[baseline_idx].min()) if baseline_idx else 0

    # ---- collapse check ----------------------------------------------------
    collapse = collapse_check(dataset, features, dev, noise_model, flip_rate,
                              seed=seed, arch=arch)
    say(
        f"collapse check: {collapse['verdict']} "
        f"(jacc {collapse['mean_pairwise_jaccard']:.4f} vs random "
        f"{collapse['random_mask_mean_jaccard']:.4f}, clear "
        f"{collapse['clear_fraction']:.2f}, ink trend "
        f"{collapse['ink_trend_final_vs_start']:.2f})"
    )

    doc = minimal_v2_doc() if arch == "v2" else minimal_doc()
    doc["arms"] = arms
    doc.update({
        "scorer": {
            "mode": scorer_mode_used,
            "exact": bool(result.exact),
            "binary": scorer.name,
            "floor_size": int(result.floor_size),
        },
        "font": {
            "glyph_count": font.count,
            "raw_bin": str(raw_bin),
            "fnv_hex": f"{font.fnv:#010x}",
        },
        "environment": {
            "device": str(dev),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "mps_available": bool(
                getattr(torch.backends, "mps", None) is not None
                and torch.backends.mps.is_available()
            ),
        },
        "models": {
            "init": {
                "params": init_params,
                "safetensors_bytes": init_bytes,
                "path": str(weights_dir / "init.safetensors"),
            },
            "noise": {
                "params": noise_params,
                "safetensors_bytes": noise_bytes,
                "path": str(weights_dir / "noise.safetensors"),
            },
        },
        "dataset": {
            "initial_states": len(dataset.initials),
            "trajectories": len(dataset.initials),
            "states": len(dataset.states),
            "transition_pairs": len(dataset.pair_src),
            "train_pairs": int(dataset.pair_train.sum()),
            "heldout_pairs": int((~dataset.pair_train).sum()),
            "elites": len(dataset.elite),
            "heldout_elites": len(dataset.heldout_elite),
        },
        "training": {
            "init_steps": cfg["init_steps"],
            "noise_steps": cfg["noise_steps"],
            "init_final_loss": float(init_loss),
            "noise_final_loss": float(noise_loss),
            "seconds": train_seconds,
        },
        "evaluation": {
            "eval_seeds": eval_seeds,
            "starts_per_arm_seed": cfg["fresh_starts"] + cfg["heldout_starts"],
            "steps_per_start": cfg["steps_per_start"],
            "proxy_states": proxy_state_count,
            "finalists": len(exact_batch) - len(baseline_idx),
            "baseline_best_exact_size": baseline_best,
        },
        "exact_evaluation": {
            "count": len(exact_batch),
            "batches": 1,
            "seconds": exact_seconds,
            "exact": bool(result.exact),
        },
        "collapse_check": collapse,
        "wall_seconds": time.perf_counter() - t0,
    })
    if arch == "v2":
        doc["v2"] = {
            "arch": "v2",
            "mixture_components": noise_model.components,
            "perturb_prob": 0.5,
            "budget_jitter": True,
            "similarity_penalty_weight": 1.0,
            "component_diversity_weight": 0.2,
            "exact_transitions": {
                "scored": int(len(exact["deltas"])),
                "train": int(len(exact["train_deltas"])),
                "validation": int(len(exact["val_deltas"])),
                "train_improved": int(exact["train_improved"]),
                "validation_improved": int(exact["val_improved"]),
                "exact": bool(exact["exact"]),
                "seconds": float(exact["seconds"]),
                "mean_p_improved": float(val_metrics["mean_p_improved"]),
                "mean_p_degraded": float(val_metrics["mean_p_degraded"]),
            },
            "collapse": {
                "within_state_sample_jaccard": float(
                    collapse.get("within_state_sample_jaccard", 0.0)
                ),
                "samples_per_state": int(collapse.get("samples_per_state", 1)),
            },
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    write_results(results_path, doc)
    say(f"results: {results_path}")
    return doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="e1-ml-experiment",
        description="PyTorch atlas experiment: train init/noise models and "
                    "evaluate the four-arm ablation with exact Rust scoring.",
    )
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW,
                        help=f"path to raw.bin (default {DEFAULT_RAW})")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help=f"output dir (default {DEFAULT_OUT})")
    parser.add_argument("--scorer", choices=("auto", "rust", "fake"), default="auto")
    parser.add_argument("--e1-binary", default=None,
                        help="explicit path to the e-1 binary")
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--budget", choices=("full", "smoke"), default="full")
    parser.add_argument("--arch", choices=("v1", "v2"), default="v1",
                        help="v2 = spatial decoder init + mixture U-Net noise "
                             "with anti-collapse training (results-v2.json)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    doc = run_pipeline(
        raw_bin=args.raw,
        out_dir=args.out,
        scorer_mode=args.scorer,
        e1_binary=args.e1_binary,
        device=args.device,
        seed=args.seed,
        budget=args.budget,
        arch=args.arch,
        quiet=args.quiet,
    )
    winner = min(
        doc["arms"].items(), key=lambda kv: (kv[1]["best_exact_size"], kv[0])
    )[0]
    results_name = "results-v2.json" if args.arch == "v2" else "results.json"
    print(json.dumps({
        "arch": args.arch,
        "winner": winner,
        "floor_size": doc["scorer"]["floor_size"],
        "exact": doc["exact_evaluation"]["exact"],
        "results": str(args.out / results_name),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
