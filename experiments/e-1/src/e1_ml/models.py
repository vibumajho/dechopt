"""Torch models: atlas initialization and noise (mutation) policies.

Both models consume the font feature vector; neither ever sees the
trajectory origin of a state. The noise model conditions only on the
*current* atlas, the font embedding and a small step/context vector — the
original initial state is not an input.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def pick_device(requested: str = "auto") -> torch.device:
    """MPS when available for model math; CPU otherwise."""
    if requested == "cpu":
        return torch.device("cpu")
    if requested in ("auto", "mps") and getattr(torch.backends, "mps", None) is not None \
            and torch.backends.mps.is_available():
        return torch.device("mps")
    if requested == "mps":
        raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False")
    return torch.device("cpu")


class FontEncoder(nn.Module):
    """Linear embedding of the fixed font feature vector."""

    def __init__(self, d_font: int, d_latent: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_font, 128), nn.ReLU(), nn.Linear(128, d_latent), nn.Tanh(),
        )

    def forward(self, font_vec: torch.Tensor) -> torch.Tensor:
        return self.net(font_vec)


class InitModel(nn.Module):
    """(font embedding, per-sample seed) -> 64x64 atlas logits.

    Different seeds sample a *distribution* of initial states; the logits
    are thresholded/sampled into candidate grids. A linear seed encoder plus
    a small MLP keeps the architecture auditable.
    """

    def __init__(self, d_font: int, d_seed: int = 16, width: int = 64,
                 height: int = 64, d_hidden: int = 256) -> None:
        super().__init__()
        self.width, self.height, self.d_seed = width, height, d_seed
        self.font_enc = FontEncoder(d_font, 64)
        self.seed_enc = nn.Sequential(nn.Linear(d_seed, 64), nn.ReLU())
        self.mlp = nn.Sequential(
            nn.Linear(128, d_hidden), nn.ReLU(),
            nn.Linear(d_hidden, d_hidden), nn.ReLU(),
            nn.Linear(d_hidden, width * height),
        )

    def forward(self, font_vec: torch.Tensor, seed: torch.Tensor) -> torch.Tensor:
        """Returns logits of shape ``(B, height, width)``."""
        z = torch.cat([self.font_enc(font_vec), self.seed_enc(seed)], dim=-1)
        return self.mlp(z).view(-1, self.height, self.width)

    def logits_to_rows(
        self, logits: torch.Tensor, threshold: float = 0.0
    ) -> np.ndarray:
        """Deterministic threshold (logit > threshold) -> LSB-first uint64
        rows ``(B, height)``, computed on CPU numpy."""
        bits = (logits.detach().cpu() > threshold).numpy()
        return pack_bit_matrix(bits)

    def sample_rows(self, logits: torch.Tensor, generator: torch.Generator | None,
                    temperature: float = 1.0) -> np.ndarray:
        """Stochastic sampling: Bernoulli(sigmoid(logits / temperature))."""
        probs = torch.sigmoid(logits / temperature)
        bits = torch.bernoulli(probs, generator=generator).detach().cpu().numpy() > 0.5
        return pack_bit_matrix(bits)


class NoiseModel(nn.Module):
    """(current atlas, font embedding, step/context) -> 64x64 flip logits.

    Next state = current XOR Bernoulli(sigmoid(logits)). The atlas enters
    through a small 3-layer 5x5 CNN; the font latent and a 4-dim context
    (step fraction, ink fraction, depth fraction, flip-rate budget) are
    tiled as extra channels before a 3x3 fusion stack.
    """

    def __init__(self, d_font: int, width: int = 64, height: int = 64,
                 d_font_latent: int = 32, d_ctx: int = 16) -> None:
        super().__init__()
        self.width, self.height = width, height
        self.font_enc = FontEncoder(d_font, d_font_latent)
        self.ctx_enc = nn.Sequential(nn.Linear(4, d_ctx), nn.ReLU())
        self.body = nn.Sequential(
            nn.Conv2d(1, 16, 5, padding=2), nn.ReLU(),
            nn.Conv2d(16, 16, 5, padding=2), nn.ReLU(),
            nn.Conv2d(16, 16, 5, padding=2), nn.ReLU(),
        )
        fused_in = 16 + d_font_latent + d_ctx
        self.head = nn.Sequential(
            nn.Conv2d(fused_in, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 1, 3, padding=1),
        )

    def forward(self, atlas_bits: torch.Tensor, font_vec: torch.Tensor,
                ctx: torch.Tensor) -> torch.Tensor:
        """``atlas_bits``: ``(B, 1, H, W)`` float; ``ctx``: ``(B, 4)``.
        Returns flip logits ``(B, H, W)``."""
        b = atlas_bits.shape[0]
        body = self.body(atlas_bits)
        font = self.font_enc(font_vec)                 # (B, d_font_latent)
        c = self.ctx_enc(ctx)                          # (B, d_ctx)
        tiled = torch.cat([
            font[:, :, None, None].expand(-1, -1, self.height, self.width),
            c[:, :, None, None].expand(-1, -1, self.height, self.width),
        ], dim=1)
        return self.head(torch.cat([body, tiled], dim=1)).squeeze(1)


def rows_to_bit_tensor(rows: np.ndarray, width: int, device: torch.device) -> torch.Tensor:
    """``(n, height)`` uint64 LSB-first rows -> ``(n, 1, height, width)``
    float tensor of 0/1 pixels."""
    from .gen import unpack_rows

    bits = unpack_rows(rows, width).astype(np.float32)
    return torch.from_numpy(bits[:, None, :, :]).to(device)


def pack_bit_matrix(bits: np.ndarray) -> np.ndarray:
    """``(n, h, w)`` bool -> ``(n, h)`` uint64 LSB-first rows."""
    n, h, w = bits.shape
    weights = (np.uint64(1) << np.arange(w, dtype=np.uint64)).astype(np.uint64)
    return (bits.astype(np.uint64) * weights).sum(axis=2, dtype=np.uint64)


def weighted_bce(logits: torch.Tensor, targets: torch.Tensor,
                 pos_weight_cap: float = 64.0) -> tuple[torch.Tensor, float]:
    """BCE with a per-batch positive weight (flips are rare), returning the
    loss and the effective pos_weight."""
    pos = targets.sum()
    neg = targets.numel() - pos
    if pos == 0:
        pw = torch.tensor(1.0, device=logits.device)
    else:
        pw = (neg / pos).clamp(max=pos_weight_cap)
    loss = nn.functional.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=pw
    )
    return loss, float(pw)


def noise_collapse_penalty(probs: torch.Tensor, floor: float = 0.01) -> torch.Tensor:
    """Anti-fixed-mask hinge: per-pixel std of predictions across the batch
    should stay above ``floor``; penalize the shortfall. A model emitting a
    constant mask regardless of the current state has ~zero std."""
    per_pixel_std = probs.std(dim=0)
    return torch.relu(floor - per_pixel_std).mean()


# ---------------------------------------------------------------------------
# v2 architectures
# ---------------------------------------------------------------------------

class InitModelV2(nn.Module):
    """Spatial initializer: (font, seed) -> 8x8x64 latent -> conv decoder.

    A learned low-resolution latent upsampled by a convolutional decoder
    gives the model a spatial inductive bias the flat v1 MLP lacked; the
    per-sample seed keeps the stochastic diversity of initials.
    """

    def __init__(self, d_font: int, d_seed: int = 16, width: int = 64,
                 height: int = 64, base: int = 64) -> None:
        super().__init__()
        if width != 64 or height != 64:
            raise ValueError("InitModelV2 decoder is fixed to a 64x64 grid")
        self.width, self.height, self.d_seed = width, height, d_seed
        self.base = base
        self.font_enc = FontEncoder(d_font, 64)
        self.seed_enc = nn.Sequential(nn.Linear(d_seed, 64), nn.ReLU())
        self.fc = nn.Linear(128, base * 8 * 8)
        self.decoder = nn.Sequential(
            nn.Conv2d(base, base, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(base, base // 2, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(base // 2, base // 4, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(base // 4, base // 8, 3, padding=1), nn.ReLU(),
            nn.Conv2d(base // 8, 1, 3, padding=1),
        )

    def forward(self, font_vec: torch.Tensor, seed: torch.Tensor) -> torch.Tensor:
        z = torch.cat([self.font_enc(font_vec), self.seed_enc(seed)], dim=-1)
        latent = self.fc(z).view(-1, self.base, 8, 8)
        return self.decoder(latent).squeeze(1)

    # v1-compatible helpers so arm/collapse code is architecture-agnostic.
    def logits_to_rows(self, logits: torch.Tensor,
                       threshold: float = 0.0) -> np.ndarray:
        bits = (logits.detach().cpu() > threshold).numpy()
        return pack_bit_matrix(bits)

    def sample_rows(self, logits: torch.Tensor, generator: torch.Generator | None,
                    temperature: float = 1.0) -> np.ndarray:
        probs = torch.sigmoid(logits / temperature).detach().cpu()
        bits = torch.bernoulli(probs, generator=generator).numpy() > 0.5
        return pack_bit_matrix(bits)


class FiLM(nn.Module):
    """Feature-wise affine conditioning (per-channel scale/shift)."""

    def __init__(self, cond_dim: int, channels: int) -> None:
        super().__init__()
        self.fc = nn.Linear(cond_dim, channels * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.fc(cond).chunk(2, dim=-1)
        return x * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]


class NoiseModelV2(nn.Module):
    """Conditional dilated residual U-Net with a K-component mixture head.

    Conditioning: current atlas (encoder input), font embedding and a 4-dim
    step/context vector, fused by FiLM into every block. The mixture head
    emits K component flip distributions plus mixture weights, so the
    policy can represent several distinct masks per state instead of one
    deterministic mean mask. Inference samples a component, then a binary
    flip mask from it (XOR flips, as before). The forward signature never
    receives a trajectory origin.
    """

    def __init__(self, d_font: int, width: int = 64, height: int = 64,
                 d_font_latent: int = 32, d_ctx: int = 16, components: int = 4,
                 base: int = 32) -> None:
        super().__init__()
        if width != 64 or height != 64:
            raise ValueError("NoiseModelV2 U-Net is fixed to a 64x64 grid")
        self.width, self.height, self.components = width, height, components
        self.font_enc = FontEncoder(d_font, d_font_latent)
        self.ctx_enc = nn.Sequential(nn.Linear(4, d_ctx), nn.ReLU())
        cond = d_font_latent + d_ctx
        self.cond_dim = cond

        c1, c2, c3 = base // 2, base, base * 2  # 16, 32, 64
        self.enc1 = nn.Sequential(nn.Conv2d(1, c1, 3, padding=1), nn.ReLU())
        self.film1 = FiLM(cond, c1)
        self.enc2 = nn.Sequential(nn.Conv2d(c1, c2, 3, padding=2, dilation=2),
                                  nn.ReLU())
        self.film2 = FiLM(cond, c2)
        self.enc3 = nn.Sequential(nn.Conv2d(c2, c3, 3, padding=2, dilation=2),
                                  nn.ReLU())
        self.film3 = FiLM(cond, c3)
        self.mid = nn.Sequential(nn.Conv2d(c3, c3, 3, padding=2, dilation=2),
                                 nn.ReLU())
        self.film_mid = FiLM(cond, c3)
        self.pool = nn.MaxPool2d(2)

        self.dec3 = nn.Sequential(nn.Conv2d(c3 + c2, c2, 3, padding=1), nn.ReLU())
        self.film_dec3 = FiLM(cond, c2)
        self.dec2 = nn.Sequential(nn.Conv2d(c2 + c1, c1, 3, padding=1), nn.ReLU())
        self.film_dec2 = FiLM(cond, c1)

        self.comp_head = nn.Conv2d(c1, components, 1)
        self.mix_head = nn.Linear(cond, components)

    def forward(self, atlas_bits: torch.Tensor, font_vec: torch.Tensor,
                ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``atlas_bits``: (B, 1, H, W); ``ctx``: (B, 4). Returns
        ``(mixture_logits (B, K), component_logits (B, K, H, W))``."""
        cond = torch.cat([self.font_enc(font_vec), self.ctx_enc(ctx)], dim=-1)
        e1 = self.film1(self.enc1(atlas_bits), cond)            # 64x64
        e2 = self.film2(self.enc2(self.pool(e1)), cond)         # 32x32
        e3 = self.film3(self.enc3(self.pool(e2)), cond)         # 16x16
        m = self.film_mid(self.mid(e3), cond) + e3              # residual
        d3 = self.film_dec3(self.dec3(torch.cat([
            torch.nn.functional.interpolate(m, scale_factor=2, mode="nearest"), e2,
        ], dim=1)), cond)                                       # 32x32
        d2 = self.film_dec2(self.dec2(torch.cat([
            torch.nn.functional.interpolate(d3, scale_factor=2, mode="nearest"), e1,
        ], dim=1)), cond)                                       # 64x64
        comp_logits = self.comp_head(d2)                        # (B, K, H, W)
        mix_logits = self.mix_head(cond)                        # (B, K)
        return mix_logits, comp_logits

    def marginal(self, mix_logits: torch.Tensor,
                 comp_logits: torch.Tensor) -> torch.Tensor:
        """Mixture-marginal flip probability (B, H, W) in [0, 1]."""
        pi = torch.softmax(mix_logits, dim=-1)                  # (B, K)
        comp_p = torch.sigmoid(comp_logits)                     # (B, K, H, W)
        return (pi[:, :, None, None] * comp_p).sum(dim=1)


def soft_jaccard_matrix(probs_flat: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Differentiable pairwise soft-Jaccard between flattened probability
    maps (rows of ``(B, H*W)``): product-intersection over soft-union."""
    dots = probs_flat @ probs_flat.T                            # (B, B)
    sums = probs_flat.sum(dim=-1)                               # (B,)
    union = sums[:, None] + sums[None, :] - dots
    return dots / (union + eps)


def cross_state_similarity_penalty(probs: torch.Tensor, tau: float = 0.05,
                                   max_pairs: int = 16) -> torch.Tensor:
    """Mean differentiable soft-Jaccard hinge across the batch: penalizes
    pairwise state similarity above ``tau`` (a fixed-mask policy has
    Jaccard ~1). Deterministic chained pairs, at most ``max_pairs``."""
    b = probs.shape[0]
    if b < 2:
        return probs.new_zeros(())
    flat = probs.reshape(b, -1)
    idx = torch.arange(b)
    pairs = [(int(idx[i]), int(idx[(i + 1) % b]))
             for i in range(0, min(b, 2 * max_pairs), 2)]
    jac = soft_jaccard_matrix(flat)
    vals = torch.stack([jac[i, j] for i, j in pairs])
    return torch.relu(vals - tau).mean()


def component_diversity_penalty(comp_probs: torch.Tensor, tau: float = 0.1,
                                eps: float = 1e-6) -> torch.Tensor:
    """Within-sample across-component soft-Jaccard hinge: pushes mixture
    components to represent *different* masks instead of copies of one."""
    b, k = comp_probs.shape[0], comp_probs.shape[1]
    if k < 2:
        return comp_probs.new_zeros(())
    flat = comp_probs.reshape(b, k, -1)
    dots = torch.einsum("bkw,blw->bkl", flat, flat)
    sums = flat.sum(dim=-1)                                     # (B, K)
    union = sums[:, :, None] + sums[:, None, :] - dots
    jac = dots / (union + eps)
    off = jac.sum(dim=(1, 2)) - jac.diagonal(dim1=1, dim2=2).sum(dim=1)
    mean_off = off / (k * (k - 1))
    return torch.relu(mean_off - tau).mean()


def mixture_flip_mask(
    model: NoiseModelV2,
    rows: np.ndarray,
    width: int,
    height: int,
    features: np.ndarray,
    device: torch.device,
    ctx: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Sample one binary flip mask via the mixture policy: component
    ~ Categorical(pi), flips ~ Bernoulli(sigma(component logits)). Returns
    ``(mask, chosen component's mean probability)``. Fully deterministic
    given ``rng``."""
    x = rows_to_bit_tensor(rows[None, :], width, device)
    font_t = torch.from_numpy(features[None, :]).to(device)
    c = torch.from_numpy(ctx[None, :].astype(np.float32)).to(device)
    model.eval()
    with torch.no_grad():
        mix_logits, comp_logits = model(x, font_t, c)
    pi = torch.softmax(mix_logits[0], dim=-1).detach().cpu().numpy()
    comp_p = torch.sigmoid(comp_logits[0]).detach().cpu().numpy()  # (K, H, W)
    k = int(rng.choice(len(pi), p=pi))
    p_k = comp_p[k]
    mask = rng.random((height, width)).astype(np.float32) < p_k
    return mask, float(p_k.mean())
