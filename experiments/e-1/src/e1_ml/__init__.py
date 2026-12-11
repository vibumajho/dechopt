"""e1-ml: PyTorch atlas-training experiment for e-1.

Submodules:
  * ``mlformat``  — strict MLA1/MLS1 codecs for the ``e-1 --ml-score`` contract
  * ``blobfont``  — raw.bin reader + font feature vector
  * ``proxy``     — corrected cost-aware proxy score (vectorized)
  * ``gen``       — deterministic donor grids, mutations, trajectories, elites
  * ``models``    — torch init / noise models (MPS or CPU)
  * ``scorer``    — Rust CLI wrapper + contract-faithful fake
  * ``results``   — validated canonical JSON result writer
  * ``pipeline``  — dataset + training + four-arm ablation orchestration
"""

from .pipeline import main

__all__ = ["main"]


if __name__ == "__main__":
    raise SystemExit(main())
