"""v3 exact-scored transition corpus with trajectory splits.

Parents are selected across all density/depth niches and trajectory
families; each parent yields four candidates from a mixture of random
Top-k flips, signed region operations, elite perturbations, and the
Rust-mirroring heuristic mutations. Every candidate is exact-scored with
the release Rust batch scorer. Splits (70/15/15) are taken over complete
trajectory families before any model training, and per-split
positive/negative/neutral delta counts are reported — exact learning is
never claimed when positives are too sparse.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from .gen import NICHES, Rng, apply_region, derive_seed, mutate, pack_bits, unpack_bits
from .mlformat import write_atomic
from .models_v3 import spearman_correlation
from .sampling_v3 import BUDGETS, gumbel_topk_indices, mask_to_rows
from .blobfont import byte_demand_table
from .proxy import proxy_scores
from .scorer import Scorer

CORPUS_SCHEMA = "e1-ml-corpus-v1"


def nearest_budget_class(flip_count: int) -> int:
    """Index of the budget bin nearest the actual flip count (used for the
    actor's budget cross-entropy when candidates come from non-Top-k
    operations)."""
    return int(min(range(len(BUDGETS)),
                   key=lambda i: abs(BUDGETS[i] - flip_count)))


def split_families(families: np.ndarray, seed: int,
                   fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
                   ) -> dict[int, str]:
    """Assign complete trajectory families to splits before any training.

    Deterministic in (family set, seed); every sample of a family lands in
    the same split, which is what prevents trajectory leakage."""
    unique = sorted({int(f) for f in families})
    order = np.random.default_rng(derive_seed(seed, 0x57, 0, 0)).permutation(
        len(unique)
    )
    n_train = int(round(fractions[0] * len(unique)))
    n_val = int(round(fractions[1] * len(unique)))
    assignment: dict[int, str] = {}
    for rank, fam_rank in enumerate(order):
        fam = unique[fam_rank]
        if rank < n_train:
            assignment[fam] = "train"
        elif rank < n_train + n_val:
            assignment[fam] = "validation"
        else:
            assignment[fam] = "test"
    return assignment


def select_parents(dataset, *, n_parents: int, seed: int) -> np.ndarray:
    """Stratified parent selection across niches and trajectory families.

    Round-robin over the 8 niches; within a niche, cycle through distinct
    trajectory families (train split families only are eligible, so the
    corpus never draws model-training parents from validation/test
    topologies)."""
    rng = np.random.default_rng(derive_seed(seed, 0xA, 1, 0))
    by_niche: list[list[int]] = [[] for _ in range(NICHES)]
    state_idx = np.arange(len(dataset.states))
    scores = proxy_scores(dataset.states, dataset.width, dataset.demand)
    for i in state_idx:
        if not dataset.train_mask[i]:
            continue  # parents come from training families only
        from .gen import niche_of

        by_niche[niche_of(dataset.states[i], dataset.width)].append(int(i))
    for niche in by_niche:
        rng.shuffle(niche)
    parents: list[int] = []
    cursor = [0] * NICHES
    while len(parents) < n_parents:
        progressed = False
        for n in range(NICHES):
            if cursor[n] < len(by_niche[n]):
                parents.append(by_niche[n][cursor[n]])
                cursor[n] += 1
                progressed = True
                if len(parents) == n_parents:
                    break
        if not progressed:
            break
    return np.array(parents, dtype=np.int64)


def candidate_for_parent(
    parent_rows: np.ndarray, kind: int, elites: list[np.ndarray],
    demand: np.ndarray, rng: np.random.Generator, width: int, height: int,
) -> tuple[np.ndarray, int]:
    """One candidate for a parent from the design's action mixture.

    kind 0: random Top-k flips; 1: signed region operation; 2: elite
    perturbation (random row band from a random elite); 3: heuristic
    mutation (Rust-mirroring menu). Returns ``(candidate_rows, k_class)``
    where ``k_class`` is the nearest budget bin of the actual flip count.
    """
    pbits = unpack_bits(parent_rows, width)
    if kind == 0:
        k = int(BUDGETS[rng.integers(0, len(BUDGETS))])
        idx = gumbel_topk_indices(rng.random((height, width)).reshape(-1), k, rng)
        flat = pbits.reshape(-1)
        flat[idx] ^= True
        cand = pack_bits(flat.reshape(height, width))
    elif kind == 1:
        bits = pbits.copy()
        rw = 1 + rng.integers(4, 24)
        rh = 1 + rng.integers(4, 24)
        sx, sy = int(rng.integers(0, width)), int(rng.integers(0, height))
        dx = int(rng.integers(-8, 9))
        dy = int(rng.integers(-8, 9))
        if dx == 0 and dy == 0:
            dy = 1
        apply_region(bits, sx, sy, int(rw), int(rh), dx, dy,
                     clear_source=bool(rng.integers(0, 2)))
        cand = pack_bits(bits)
    elif kind == 2 and elites:
        bits = pbits.copy()
        elite = elites[int(rng.integers(0, len(elites)))]
        ebits = unpack_bits(elite, width)
        band = 1 + int(rng.integers(0, min(8, height)))
        r0 = int(rng.integers(0, height))
        for r in range(r0, min(r0 + band, height)):
            bits[r] = ebits[r]
        cand = pack_bits(bits)
    else:
        partner = elites[int(rng.integers(0, len(elites)))] if elites else parent_rows
        cand = mutate(Rng(derive_seed(int(rng.integers(0, 1 << 62)), 3, 4, 5)),
                      parent_rows, partner, width)
    flip = np.bitwise_xor(parent_rows, cand)
    k_actual = int(np.bitwise_count(flip).sum())
    return np.asarray(cand, dtype=np.uint64), nearest_budget_class(k_actual)


@dataclass
class Corpus:
    parent_rows: np.ndarray        # (P, H) uint64
    parent_sizes: np.ndarray       # (P,) int64
    rows: np.ndarray               # (N, H) uint64 candidate states
    masks: np.ndarray              # (N, H) uint64 flip masks
    sizes: np.ndarray              # (N,) int64 exact sizes
    deltas: np.ndarray             # (N,) int64 parent - candidate
    k_actual: np.ndarray           # (N,) int64 true flip counts
    k_class: np.ndarray            # (N,) int64 nearest budget bin
    action_kind: np.ndarray        # (N,) int64 0..3
    parent_of: np.ndarray          # (N,) int64 index into parent arrays
    family_of: np.ndarray          # (N,) int64 trajectory family
    niche_of_: np.ndarray          # (N,) int64 niche
    split_of: np.ndarray           # (N,) int64 0 train / 1 val / 2 test
    seed_of: np.ndarray            # (N,) int64 deterministic action seed
    meta: dict

    def subset(self, split: str) -> "Corpus":
        code = {"train": 0, "validation": 1, "test": 2}[split]
        sel = np.flatnonzero(self.split_of == code)
        return Corpus(
            parent_rows=self.parent_rows,
            parent_sizes=self.parent_sizes,
            rows=self.rows[sel], masks=self.masks[sel], sizes=self.sizes[sel],
            deltas=self.deltas[sel], k_actual=self.k_actual[sel],
            k_class=self.k_class[sel], action_kind=self.action_kind[sel],
            parent_of=self.parent_of[sel], family_of=self.family_of[sel],
            niche_of_=self.niche_of_[sel], split_of=self.split_of[sel],
            seed_of=self.seed_of[sel], meta=self.meta,
        )


def build_corpus(
    glyph_rows: np.ndarray,
    dataset,
    scorer: Scorer,
    *,
    n_parents: int = 1024,
    candidates_per_parent: int = 4,
    seed: int,
    out_dir: Path,
    width: int = 64,
    height: int = 64,
    score_chunk: int = 512,
) -> Corpus:
    """Build, exact-score and persist the transition corpus (one batched
    scorer pass per chunk; scores collected strictly by index)."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    demand = byte_demand_table(glyph_rows)

    parent_idx = select_parents(dataset, n_parents=n_parents, seed=seed)
    parent_rows = dataset.states[parent_idx].astype(np.uint64)
    batch = _score(scorer, parent_rows, width, height)
    parent_sizes = batch.sizes

    # Elite perturbation pool: top proxy states per niche from training
    # trajectories (deterministic, bounded).
    elites: list[np.ndarray] = []
    scores = proxy_scores(dataset.states, width, demand)
    train_idx = np.flatnonzero(dataset.train_mask)
    per_niche: list[list[int]] = [[] for _ in range(NICHES)]
    from .gen import niche_of

    for i in train_idx:
        per_niche[niche_of(dataset.states[i], width)].append(int(i))
    for niche in per_niche:
        niche.sort(key=lambda i: -int(scores[i]))
        for i in niche[:4]:
            elites.append(np.array(dataset.states[i], dtype=np.uint64))

    fam_of_parent = dataset.traj_of_state[parent_idx]
    assignment = split_families(dataset.traj_of_state, seed)
    # families that never appear in a split assignment default to test
    rows_list: list[np.ndarray] = []
    masks_list: list[np.ndarray] = []
    sizes_list: list[int] = []
    deltas_list: list[int] = []
    k_act_list: list[int] = []
    k_cls_list: list[int] = []
    kind_list: list[int] = []
    parent_of_list: list[int] = []
    family_list: list[int] = []
    niche_list: list[int] = []
    split_list: list[str] = []
    seed_list: list[int] = []

    from .gen import niche_of as _niche_of

    for pi, p_idx in enumerate(parent_idx):
        fam = int(dataset.traj_of_state[p_idx])
        niche = int(_niche_of(parent_rows[pi], width))
        for c in range(candidates_per_parent):
            action_seed = derive_seed(seed, 0xCA, pi, c)
            rng = np.random.default_rng(action_seed)
            cand, kcls = candidate_for_parent(
                parent_rows[pi], c % 4, elites, demand, rng, width, height
            )
            rows_list.append(cand)
            masks_list.append(np.bitwise_xor(parent_rows[pi], cand))
            kind_list.append(c % 4)
            parent_of_list.append(pi)
            family_list.append(fam)
            niche_list.append(niche)
            split_list.append(assignment.get(fam, "test"))
            seed_list.append(action_seed)
            k_act_list.append(int(np.bitwise_count(masks_list[-1]).sum()))
            k_cls_list.append(kcls)

    cand_rows = np.stack(rows_list).astype(np.uint64)
    n = len(cand_rows)
    cand_sizes = np.zeros(n, dtype=np.int64)
    for lo in range(0, n, score_chunk):
        chunk = cand_rows[lo:lo + score_chunk]
        batch = _score(scorer, chunk, width, height)
        cand_sizes[lo:lo + len(chunk)] = batch.sizes
    masks = np.stack(masks_list).astype(np.uint64)
    deltas = parent_sizes[np.array(parent_of_list)] - cand_sizes
    split_code = np.array([{"train": 0, "validation": 1, "test": 2}[s]
                           for s in split_list], dtype=np.int64)
    seed_arr = np.array(seed_list, dtype=np.uint64)  # seeds are full u64

    corpus = Corpus(
        parent_rows=parent_rows,
        parent_sizes=parent_sizes.astype(np.int64),
        rows=cand_rows,
        masks=masks,
        sizes=cand_sizes,
        deltas=deltas,
        k_actual=np.array(k_act_list, dtype=np.int64),
        k_class=np.array(k_cls_list, dtype=np.int64),
        action_kind=np.array(kind_list, dtype=np.int64),
        parent_of=np.array(parent_of_list, dtype=np.int64),
        family_of=np.array(family_list, dtype=np.int64),
        niche_of_=np.array(niche_list, dtype=np.int64),
        split_of=split_code,
        seed_of=seed_arr,
        meta={},
    )
    seconds = time.perf_counter() - t0
    save_corpus(corpus, out_dir, seed=seed, seconds=seconds,
                exact=type(scorer).__name__ != "FakeScorer")
    return corpus


def _score(scorer: Scorer, rows: np.ndarray, width: int, height: int):
    from .mlformat import AtlasBatch

    batch = AtlasBatch(width=width, height=height, rows=np.asarray(rows, np.uint64))
    return scorer.score(batch.rows, batch.width, batch.height)


def corpus_split_counts(corpus: Corpus) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for split, code in (("train", 0), ("validation", 1), ("test", 2)):
        sel = corpus.split_of == code
        d = corpus.deltas[sel]
        counts[split] = {
            "pairs": int(sel.sum()),
            "positive": int((d > 0).sum()),
            "negative": int((d < 0).sum()),
            "neutral": int((d == 0).sum()),
        }
    return counts


def save_corpus(corpus: Corpus, out_dir: Path, *, seed: int, seconds: float,
                exact: bool) -> None:
    """Persist tensors (safetensors) and validated canonical metadata."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {
        "parent_rows": torch.from_numpy(corpus.parent_rows.copy()),
        "parent_sizes": torch.from_numpy(corpus.parent_sizes.copy()),
        "rows": torch.from_numpy(corpus.rows.copy()),
        "masks": torch.from_numpy(corpus.masks.copy()),
        "sizes": torch.from_numpy(corpus.sizes.copy()),
        "deltas": torch.from_numpy(corpus.deltas.copy()),
        "k_actual": torch.from_numpy(corpus.k_actual.copy()),
        "k_class": torch.from_numpy(corpus.k_class.copy()),
        "action_kind": torch.from_numpy(corpus.action_kind.copy()),
        "parent_of": torch.from_numpy(corpus.parent_of.copy()),
        "family_of": torch.from_numpy(corpus.family_of.copy()),
        "niche": torch.from_numpy(corpus.niche_of_.copy()),
        "split": torch.from_numpy(corpus.split_of.copy()),
        "seed_of": torch.from_numpy(corpus.seed_of.copy()),
    }
    save_file({k: v.contiguous() for k, v in tensors.items()},
              str(out_dir / "corpus.safetensors"))
    counts = corpus_split_counts(corpus)
    meta = {
        "schema": CORPUS_SCHEMA,
        "seed": int(seed),
        "exact": bool(exact),
        "seconds": float(seconds),
        "parents": int(len(corpus.parent_rows)),
        "candidates": int(len(corpus.rows)),
        "width": 64,
        "height": 64,
        "splits": counts,
        "files": {"tensors": "corpus.safetensors", "metadata": "meta.json"},
    }
    data = write_corpus_metadata(out_dir / "meta.json", meta)
    corpus.meta = json.loads(data.decode("utf-8"))


def validate_corpus_metadata(meta: dict) -> None:
    """Schema checks for the corpus metadata document."""
    if meta.get("schema") != CORPUS_SCHEMA:
        raise ValueError(f"schema must be {CORPUS_SCHEMA!r}")
    for key, ty in (("seed", int), ("parents", int), ("candidates", int),
                    ("width", int), ("height", int)):
        v = meta.get(key)
        if not isinstance(v, int) or isinstance(v, bool):
            raise ValueError(f"{key} must be int")
    if not isinstance(meta.get("exact"), bool):
        raise ValueError("exact must be bool")
    if not isinstance(meta.get("seconds"), (int, float)) or \
            isinstance(meta.get("seconds"), bool):
        raise ValueError("seconds must be float")
    splits = meta.get("splits")
    if not isinstance(splits, dict) or set(splits) != {
        "train", "validation", "test"
    }:
        raise ValueError("splits must cover train/validation/test")
    for name, sc in splits.items():
        for key in ("pairs", "positive", "negative", "neutral"):
            v = sc.get(key)
            if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                raise ValueError(f"splits.{name}.{key} must be a non-negative int")
    files = meta.get("files")
    if not isinstance(files, dict) or set(files) != {"tensors", "metadata"}:
        raise ValueError("files must list tensors and metadata")


def corpus_metadata_bytes(meta: dict) -> bytes:
    validate_corpus_metadata(meta)
    return (json.dumps(meta, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def write_corpus_metadata(path: Path, meta: dict) -> bytes:
    """Canonical, atomic, re-read-validated metadata write."""
    data = corpus_metadata_bytes(meta)
    write_atomic(path, data)
    reread = json.loads(Path(path).read_text("utf-8"))
    validate_corpus_metadata(reread)
    if corpus_metadata_bytes(reread) != data:
        raise ValueError(f"{path}: corpus metadata re-read mismatch")
    return data


def load_corpus(out_dir: Path) -> Corpus:
    """Load a persisted corpus (tensors + metadata) and re-validate."""
    out_dir = Path(out_dir)
    from safetensors.torch import load_file

    t = load_file(str(out_dir / "corpus.safetensors"))
    meta = json.loads((out_dir / "meta.json").read_text("utf-8"))
    validate_corpus_metadata(meta)
    n = int(t["rows"].shape[0])
    corpus = Corpus(
        parent_rows=t["parent_rows"].numpy(),
        parent_sizes=t["parent_sizes"].numpy(),
        rows=t["rows"].numpy(),
        masks=t["masks"].numpy(),
        sizes=t["sizes"].numpy(),
        deltas=t["deltas"].numpy(),
        k_actual=t["k_actual"].numpy(),
        k_class=t["k_class"].numpy(),
        action_kind=t["action_kind"].numpy(),
        parent_of=t["parent_of"].numpy(),
        family_of=t["family_of"].numpy(),
        niche_of_=t["niche"].numpy(),
        split_of=t["split"].numpy(),
        seed_of=t["seed_of"].numpy(),
        meta=meta,
    )
    if len(corpus.masks) != n or len(corpus.sizes) != n or len(corpus.deltas) != n:
        raise ValueError("corpus tensors disagree on candidate count")
    return corpus


def critic_validation_metrics(corpus: Corpus, pred_sizes: np.ndarray,
                              pred_ranks: np.ndarray,
                              split: str = "validation") -> dict:
    """Spearman correlation (size) and pairwise ranking accuracy on one
    split. ``pred_sizes``/``pred_ranks`` must cover the FULL corpus in
    corpus order; the function selects the split (untouched trajectories
    when the caller passes a validation/test split)."""
    code = {"train": 0, "validation": 1, "test": 2}[split]
    sel = corpus.split_of == code
    if sel.sum() < 2 or len(pred_sizes) != len(corpus.sizes):
        return {"spearman": 0.0, "pairwise_accuracy": 0.0, "pairs": 0}
    sizes = corpus.sizes[sel]
    parents = corpus.parent_of[sel]
    rho = spearman_correlation(pred_sizes[sel], sizes)
    ii, jj = np.triu_indices(sel.sum(), k=1)
    keep = (parents[ii] == parents[jj]) & ((sizes[ii] - sizes[jj]) != 0)
    if keep.sum() == 0:
        return {"spearman": rho, "pairwise_accuracy": 0.0, "pairs": 0}
    i, j = ii[keep], jj[keep]
    smaller = (sizes[i] < sizes[j]).astype(int)
    agree = ((pred_ranks[sel][i] > pred_ranks[sel][j]).astype(int) == smaller)
    return {
        "spearman": rho,
        "pairwise_accuracy": float(agree.mean()),
        "pairs": int(keep.sum()),
    }
