# e-1 learned atlas models

## Outcome

The learned initialization/noise experiments did **not** produce a floor-beating
atlas. No model weights are tracked in git or LFS. Generated weights and result
files remain under `target/e-1-ml/`.

The v3 architecture implemented the main-agent design in
[`agent-docs/e-1-neural-atlas-design.md`](../../agent-docs/e-1-neural-atlas-design.md).
It fixed the earlier empty/fixed-mask failures and learned exact improvements
during search, but those improvements did not generalize into a smaller font.
The deterministic `trained-parts` floor and the `huf7-band64` leader are
unchanged; see [`RESULTS.md`](RESULTS.md).

## Workspace and exact scorer

The repository root is a uv workspace with a Python project at
`experiments/e-1`. Dependency versions and the interpreter pin are owned by
`uv.lock` and `.python-version`. PyTorch used MPS for model training and
proposal generation.

`src/ml.rs` adds `e-1 --ml-score <INPUT> <OUTPUT>`, a validated binary batch
interface between Python atlas proposals and the exact Rust encoder. Candidate
encodes run in parallel and are collected by index. Python and Rust share the
canonical `MLA1` request and `MLS1` response layouts, including exact lengths,
atlas bit order, checked counts, and unframed MPT3 candidate sizes.

Reproduce the environment and tests:

```sh
uv sync
uv run pytest experiments/e-1/tests
cargo test --release -p e-1
```

## Corrected v1/v2 comparison

A bit-unpacking defect was found during v2 analysis: rows were shifted by bit
masks rather than shift amounts, corrupting dataset states. The primitives were
fixed and regression-tested, and **both generations were rerun**. Only those
corrected results are recorded here.

The corrected corpus contained 157 initial states, 28,417 states, and 28,260
transition pairs, with every fifth trajectory held out. Exact floor: 39,765 B.

| Arm | v1 best exact B | v2 best exact B |
|---|---:|---:|
| random init / random noise | 39,765 tie | 39,765 tie |
| learned init / random noise | 39,765 tie | 39,765 tie |
| random init / learned noise | 39,765 tie | 39,765 tie |
| learned init / learned noise | 41,821 | 42,694 |

The donor/elite baseline was 42,005 B. No arm in either generation had a strict
non-floor win.

- v1 avoided an empty-mask attractor but proposed far too many flips per action
  for budget-matched comparisons.
- v2's spatial initializer used fewer parameters, but its mixture noise policy
  collapsed to essentially zero flips everywhere. This was an objective failure,
  not evidence that more layers would help.

Run these corrected experiments with:

```sh
uv run e1-ml --scorer rust --device auto --budget full --arch v1
uv run e1-ml --scorer rust --device auto --budget full --arch v2
```

## v3: budgeted actor–critic design

The main-agent v3 design used:

- A shared convolutional glyph encoder and 128-dimensional font embedding
- A spatial latent initializer with exact ink-budget sampling
- A residual/dilated U-Net actor that chooses **Stop or exactly k distinct
  pixels**, with Gumbel-Top-k actions
- An exact-size/ranking/value critic
- Preference pretraining followed by active exact-reward REINFORCE
- Deterministic CPU hard-mask sampling and Rust exact verification

The actor and initializer therefore cannot express the v2 empty-marginal action
or v1's unbounded Bernoulli action.

### Exact transition corpus

- 1,024 parent states and 4,096 candidates
- 5,120 exact scores including parents: 615.7 s of Rust scoring
- 739 train, 178 validation, and 162 test exact-improving transitions
- Complete trajectory-family splits before training

Exact preference data was therefore abundant. The untouched-trajectory critic
reached test Spearman **0.48** and pairwise accuracy **0.58**: useful but not a
precise compressed-size oracle.

### Four-arm results

All arms used three seeds and matched exact-evaluation caps. Every
`best_nonfloor_exact_size` was `-1`; all apparent best values below are floor
 ties from near-blank states, never strict wins.

| Arm | Best exact B | Delta vs 39,765 B floor |
|---|---:|---:|
| random init / random Top-k | 39,765 tie | 0 |
| learned init / random Top-k | 41,671 | −1,906 |
| random init / learned actor | 39,765 tie | 0 |
| learned init / learned actor | 41,726 | −1,961 |

Active Stage B search found exact improvements with mean reward **+0.722**, but
its best result was 41,836 B. The learned initializer was worse than random
initialization. The final floor tie was scored twice by the Rust oracle
(`winner_verified: true`).

### Policy behavior

The previous fixed-mask and empty-mask failures were removed:

- Across-state Jaccard: **0.0014**
- Within-state Jaccard: **0.0016**
- Unique states in the measured Stage B probe: 167

The remaining behavior was **Stop-heavy and single-pixel conservative**:

- Stop rate approximately 0.57
- Most final-update actions selected k=1
- Approximately 2.5 flips/action versus 70.2 for the random policy

The recorded ink-trend metric also suggested clearing, but it sums only active
(non-Stopped) states. Heavy Stop biases that metric. The accurate conclusion is
mild clearing bias rather than runaway ink destruction.

### v3 artifacts and timing

- Initializer: 639,905 parameters
- Actor: 1,007,091 parameters
- Critic: 172,259 parameters
- Font encoder: 135,936 parameters
- Complete cycle: 636.1 s, including the already computed corpus
- Weights: safetensors under `target/e-1-ml/weights/`

Run it with:

```sh
uv run python -m e1_ml.train_v3 --scorer rust --device auto
```

The implementation and ordinary tests match
[`agent-docs/e-1-neural-atlas-design.md`](../../agent-docs/e-1-neural-atlas-design.md).
Any future work must change the learned objective or proposal distribution, not
merely add layers.

## Atlas benefit bounds

`src/parts.rs` now also exposes an exact per-glyph base-cost ledger and an
atlas-benefit estimator. The ledger validates each font's per-glyph mode, body,
exception, and gap costs against its total structural bytes.

The bound is deliberately labeled an estimate, not a general no-win proof. On
the measured donor layouts, only **6–9 glyphs** were exactly reconstructable by
one atlas placement. Its aggregate optimistic headroom was much larger but too
loose to guide acceptance. It does not establish a maximum beneficiary count
across all atlases and does not replace exact scoring.

## Conclusion

The experiments now cover learned initialization, learned binary noise,
spatial/stochastic architectures, and exact-reward actor–critic search. None
beat the deterministic floor. The most important remaining problems are the
quality and diversity of proposed atlases and the weak critic/generalization,
not neural-network capacity.

No weight file meets the design's LFS gate: a strict held-out exact-size win,
reproduced across at least three seeds without a collapsed policy.
