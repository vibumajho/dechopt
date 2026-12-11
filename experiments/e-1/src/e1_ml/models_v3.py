"""v3 networks: shared font encoder, spatial initializer, residual/dilated
U-Net actor (Stop + exact-k Gumbel-Top-k), and exact-size/ranking critic.

Architecture authority: agent-docs/e-1-neural-atlas-design.md. The split of
modules and the objective/action space follow that document exactly.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _silu_gn(conv: nn.Module, channels: int, groups: int = 8) -> list[nn.Module]:
    return [conv, nn.GroupNorm(groups, channels), nn.SiLU()]


class ResidualBlock(nn.Module):
    """GN -> SiLU -> 3x3 conv -> GN -> SiLU -> 3x3 conv, plus a channel
    projection on the skip when needed."""

    def __init__(self, channels: int, dilation: int = 1, groups: int = 8) -> None:
        super().__init__()
        pad = dilation
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=pad, dilation=dilation)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=pad, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class FiLM(nn.Module):
    """Per-channel affine modulation from a conditioning vector."""

    def __init__(self, cond_dim: int, channels: int) -> None:
        super().__init__()
        self.fc = nn.Linear(cond_dim, channels * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.fc(cond).chunk(2, dim=-1)
        return x * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]


class FontEncoderV3(nn.Module):
    """Shared glyph encoder (design 'Font representation').

    [N, 1, 8, 8] glyphs -> conv 1->16 SiLU -> conv 16->32 SiLU ->
    flatten 2048 -> linear -> 64 per glyph -> mean+max pool over glyphs ->
    concatenated 128-dimensional embedding. Computed once per pass; may be
    frozen during active search.
    """

    def __init__(self, d_out: int = 128) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc = nn.Linear(32 * 8 * 8, d_out // 2)

    def forward(self, glyphs: torch.Tensor) -> torch.Tensor:
        """``glyphs``: (N, 1, 8, 8) float. Returns (128,) when unbatched,
        (B, 128) for a leading batch dimension."""
        h = F.silu(self.conv1(glyphs))
        h = F.silu(self.conv2(h))
        h = self.fc(h.flatten(1))                 # (N, 64)
        if h.dim() == 2:                          # pool over glyphs
            mean = h.mean(dim=0)
            mx = h.amax(dim=0)
            return torch.cat([mean, mx], dim=-1)
        mean = h.mean(dim=1)
        mx = h.amax(dim=1)
        return torch.cat([mean, mx], dim=-1)


class InitializerV3(nn.Module):
    """Spatial latent initializer with controlled ink budgets.

    font 128 + z 32 + niche 16 -> MLP -> 4x4x64 -> decoder at 4, 8, 16, 32,
    64 pixel scales (nearest upsampling + 3x3 convs, channels
    64 -> 48 -> 32 -> 24 -> 16, two residual blocks per scale, GroupNorm +
    SiLU, FiLM from font+z per scale) -> per-pixel atlas score + 8 ink
    budget logits. Inference samples a budget, then exactly that many
    pixels via Gumbel-Top-k.
    """

    SCALES = (64, 48, 32, 24, 16)  # channels at 4, 8, 16, 32, 64 px

    def __init__(self, d_font: int = 128, d_z: int = 32, d_niche: int = 16,
                 n_niches: int = 8) -> None:
        super().__init__()
        self.d_z = d_z
        self.niche_emb = nn.Embedding(n_niches, d_niche)
        self.fc = nn.Linear(d_font + d_z + d_niche, 64 * 4 * 4)
        c4, c8, c16, c32, c64 = self.SCALES
        cond = d_font + d_z
        self.stem = nn.Sequential(nn.Conv2d(64, c4, 3, padding=1), nn.SiLU())
        self.res40 = ResidualBlock(c4)
        self.res41 = ResidualBlock(c4)
        self.film4 = FiLM(cond, c4)
        self.up8 = nn.Conv2d(c4, c8, 3, padding=1)
        self.res80 = ResidualBlock(c8)
        self.res81 = ResidualBlock(c8)
        self.film8 = FiLM(cond, c8)
        self.up16 = nn.Conv2d(c8, c16, 3, padding=1)
        self.res160 = ResidualBlock(c16)
        self.res161 = ResidualBlock(c16)
        self.film16 = FiLM(cond, c16)
        self.up32 = nn.Conv2d(c16, c32, 3, padding=1)
        self.res320 = ResidualBlock(c32)
        self.res321 = ResidualBlock(c32)
        self.film32 = FiLM(cond, c32)
        self.up64 = nn.Conv2d(c32, c64, 3, padding=1)
        self.res640 = ResidualBlock(c64)
        self.res641 = ResidualBlock(c64)
        self.film64 = FiLM(cond, c64)
        self.head = nn.Conv2d(c64, 1, 3, padding=1)
        self.budget_head = nn.Sequential(
            nn.Linear(d_font + d_z, 64), nn.SiLU(), nn.Linear(64, 8),
        )

    def forward(self, font_vec: torch.Tensor, z: torch.Tensor,
                niche_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cond = torch.cat([font_vec, z], dim=-1)
        h = self.fc(torch.cat([font_vec, z,
                               self.niche_emb(niche_idx)], dim=-1))
        h = self.stem(h.view(-1, 64, 4, 4))
        h = self.film4(self.res41(self.res40(h)), cond)
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.film8(self.res81(self.res80(self.up8(h))), cond)
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.film16(self.res161(self.res160(self.up16(h))), cond)
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.film32(self.res321(self.res320(self.up32(h))), cond)
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.film64(self.res641(self.res640(self.up64(h))), cond)
        score = self.head(h)                          # (B, 1, 64, 64)
        budget_logits = self.budget_head(cond)        # (B, 8)
        return score, budget_logits


class ActorV3(nn.Module):
    """Conditional discrete-mutation actor: residual/dilated U-Net with
    Stop, a 9-way flip-budget head and per-pixel flip scores.

    Encoder 16 -> 32 -> 64 -> 96 at 64/32/16/8 px scales, two residual
    3x3 blocks per scale (GroupNorm + SiLU), bottleneck blocks with
    dilation 1 then 2, decoder skips from each encoder scale, FiLM
    conditioning from font + step + budget context at every scale, and a
    global mean+max pooled bottleneck feeding the Stop and budget heads.
    Inputs are the current atlas, the font embedding, the step embedding
    and the remaining-budget context; the trajectory origin is never an
    input.
    """

    ENC = (16, 32, 64, 96)  # channels at 64, 32, 16, 8 px
    MAX_STEPS = 32

    def __init__(self, d_font: int = 128, d_step: int = 16, d_budget: int = 8,
                 n_budgets: int = 9) -> None:
        super().__init__()
        c1, c2, c3, c4 = self.ENC
        cond = d_font + d_step + d_budget
        self.cond_dim = cond
        self.step_emb = nn.Embedding(self.MAX_STEPS + 1, d_step)
        self.cond_fc = nn.Sequential(nn.Linear(cond, 128), nn.SiLU(),
                                     nn.Linear(128, cond))

        self.in_proj = nn.Conv2d(1, c1, 3, padding=1)
        self.enc1 = nn.Sequential(ResidualBlock(c1), ResidualBlock(c1))
        self.film1 = FiLM(cond, c1)
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.enc2 = nn.Sequential(ResidualBlock(c2), ResidualBlock(c2))
        self.film2 = FiLM(cond, c2)
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.enc3 = nn.Sequential(ResidualBlock(c3), ResidualBlock(c3))
        self.film3 = FiLM(cond, c3)
        self.down3 = nn.Conv2d(c3, c4, 3, stride=2, padding=1)
        # bottleneck: two blocks, dilation 1 then 2 (design)
        self.mid = nn.Sequential(ResidualBlock(c4, dilation=1),
                                 ResidualBlock(c4, dilation=2))
        self.film4 = FiLM(cond, c4)

        self.up3 = nn.ConvTranspose2d(c4, c3, 4, stride=2, padding=1)
        self.dec3 = nn.Sequential(ResidualBlock(c3))
        self.film_dec3 = FiLM(cond, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, 4, stride=2, padding=1)
        self.dec2 = nn.Sequential(ResidualBlock(c2))
        self.film_dec2 = FiLM(cond, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, 4, stride=2, padding=1)
        self.dec1 = nn.Sequential(ResidualBlock(c1))
        self.film_dec1 = FiLM(cond, c1)

        self.flip_head = nn.Conv2d(c1, 1, 3, padding=1)
        self.pool_fc = nn.Sequential(nn.Linear(2 * c4, 128), nn.SiLU())
        self.stop_head = nn.Linear(128, 1)
        self.budget_head = nn.Linear(128, n_budgets)

    def _cond(self, font_vec: torch.Tensor, step_idx: torch.Tensor,
              budget_ctx: torch.Tensor) -> torch.Tensor:
        step = self.step_emb(step_idx.reshape(-1).clamp(0, self.MAX_STEPS))
        return self.cond_fc(torch.cat([font_vec, step, budget_ctx], dim=-1))

    def forward(self, atlas: torch.Tensor, font_vec: torch.Tensor,
                step_idx: torch.Tensor,
                budget_ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor,
                                                   torch.Tensor]:
        """``atlas``: (B, 1, 64, 64). Returns ``(stop_logit (B,),
        budget_logits (B, 9), flip_scores (B, 1, 64, 64))``."""
        cond = self._cond(font_vec, step_idx, budget_ctx)
        e1 = self.film1(self.enc1(self.in_proj(atlas)), cond)       # 64px
        e2 = self.film2(self.enc2(self.down1(e1)), cond)            # 32px
        e3 = self.film3(self.enc3(self.down2(e2)), cond)            # 16px
        m = self.film4(self.mid(self.down3(e3)), cond)              # 8px
        pooled = torch.cat([m.mean(dim=(2, 3)), m.amax(dim=(2, 3))], dim=-1)
        stop_logit = self.stop_head(self.pool_fc(pooled)).squeeze(-1)
        budget_logits = self.budget_head(self.pool_fc(pooled))
        d3 = self.film_dec3(self.dec3(self.up3(m) + e3), cond)      # 16px
        d2 = self.film_dec2(self.dec2(self.up2(d3) + e2), cond)     # 32px
        d1 = self.film_dec1(self.dec1(self.up1(d2) + e1), cond)     # 64px
        flip_scores = self.flip_head(d1)
        return stop_logit, budget_logits, flip_scores


class CriticV3(nn.Module):
    """Smaller spatial critic with the same atlas/font conditioning.

    Outputs (1) exact-size regression in normalized units (bytes/4096),
    (2) a pairwise ranking score, (3) a state value for the actor baseline.
    The critic never determines the winner; exact Rust scoring is the only
    acceptance oracle.
    """

    def __init__(self, d_font: int = 128) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.SiLU(),
            ResidualBlock(32),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.SiLU(),
            ResidualBlock(48),
        )
        self.fc = nn.Sequential(
            nn.Linear(48 * 2 + d_font, 256), nn.SiLU(),
            nn.Linear(256, 128), nn.SiLU(),
        )
        self.size_head = nn.Linear(128, 1)
        self.rank_head = nn.Linear(128, 1)
        self.value_head = nn.Linear(128, 1)

    def forward(self, atlas: torch.Tensor,
                font_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor,
                                                 torch.Tensor]:
        """``atlas``: (B, 1, 64, 64). Returns ``(size_norm (B,),
        rank_score (B,), value (B,))``; size_norm is bytes/4096."""
        h = self.enc(atlas)
        pooled = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=-1)
        h = self.fc(torch.cat([pooled, font_vec], dim=-1))
        return (self.size_head(h).squeeze(-1),
                self.rank_head(h).squeeze(-1),
                self.value_head(h).squeeze(-1))


def pairwise_ranking_loss(rank_scores: torch.Tensor, sizes: torch.Tensor,
                          parent_idx: torch.Tensor,
                          min_gap: float = 1e-6) -> torch.Tensor:
    """Logistic ranking loss over every same-parent pair with a known
    strict size order: rank_score(i) > rank_score(j) must hold when
    size(i) < size(j) (smaller is better)."""
    b = sizes.shape[0]
    if b < 2:
        return rank_scores.new_zeros(())
    ii, jj = torch.triu_indices(b, b, offset=1, device=sizes.device)
    keep = (parent_idx[ii] == parent_idx[jj]) & \
           ((sizes[ii] - sizes[jj]).abs() > min_gap)
    if keep.sum() == 0:
        return rank_scores.new_zeros(())
    i, j = ii[keep], jj[keep]
    # label 1 where candidate i is strictly smaller than j
    label = (sizes[i] < sizes[j]).float()
    diff = rank_scores[i] - rank_scores[j]
    return F.binary_cross_entropy_with_logits(diff, label)


def spearman_correlation(pred: np.ndarray, target: np.ndarray) -> float:
    """Rank correlation (Pearson over ranks, ties averaged) — used for the
    critic's held-out validation metric."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred.size < 2 or pred.size != target.size:
        return 0.0
    rp = _average_ranks(pred)
    rt = _average_ranks(target)
    rp -= rp.mean()
    rt -= rt.mean()
    denom = np.sqrt((rp * rp).sum() * (rt * rt).sum())
    if denom == 0:
        return 0.0
    return float((rp * rt).sum() / denom)


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="stable")
    ranks = np.empty(x.size, dtype=np.float64)
    ranks[order] = np.arange(x.size, dtype=np.float64)
    # average ties
    sorted_x = x[order]
    i = 0
    while i < x.size:
        j = i
        while j + 1 < x.size and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks
