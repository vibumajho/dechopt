# e-1 neural atlas design: budgeted actor–critic search

Status: implemented and evaluated. This page remains the architecture authority
for the v3 implementation. Corrected v1–v3 measurements and the negative outcome
are documented in [`experiments/e-1/ML.md`](../experiments/e-1/ML.md).

## Why the previous models failed

The corrected experiments established two different failure modes:

- v1 had no useful flip-budget constraint. Its learned policy could change a
  large fraction of the atlas, making arm comparisons budget-inconsistent.
- v2 had a degenerate empty-mask optimum. Marginal pixel BCE, sparsity, and a
  cross-state similarity penalty were all satisfied by predicting no flips.
- Exact transitions were too few to teach exact-size improvement, and the proxy
  saturated at states that were not exact-size winners.

Adding layers cannot fix those objective/action-space problems. The next model
must make nonempty, cardinality-bounded discrete decisions and optimize an exact
reward.

Relevant prior work:

- [Categorical Reparameterization with Gumbel-Softmax](https://arxiv.org/abs/1611.01144)
  for differentiable categorical decisions.
- [Reparameterizable Subset Sampling via Continuous Relaxations](https://arxiv.org/abs/1901.10517)
  for relaxed Gumbel-Top-k subset selection.
- [Neural Combinatorial Optimization with Reinforcement Learning](https://arxiv.org/abs/1611.09940)
  for policy-gradient optimization against a discrete objective and active
  search on a single instance.
- [Structured Denoising Diffusion Models in Discrete State-Spaces](https://arxiv.org/abs/2107.03006)
  as a fallback pretraining idea if direct policy learning fails, not as the
  initial implementation.
- [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
  for the multi-scale encoder/decoder pattern. No source code is copied.

## Non-negotiable behavior

1. An action is **Stop** or **flip exactly k distinct pixels**, with
   `k ∈ {1, 2, 4, 8, 16, 32, 64, 128, 256}`. Zero-flip is represented only by
   Stop, never by an empty marginal mask.
2. Atlas transition is exactly `atlas_next = atlas XOR mask`.
3. Exact Rust encoded size is the primary reward. Proxy score may be used for
   data stratification but not as the principal learned reward.
4. Training and validation split by complete atlas trajectory/topology before
   scoring. The font itself is intentionally shared and overfit.
5. Final hard-mask inference is deterministic for fixed weights and seed,
   independent of worker schedule and MPS reduction behavior.
6. Model weights enter git LFS only after a measured strict exact-size win
   without policy collapse. Otherwise they remain under `target/`.

## Data

Build an exact-scored transition corpus rather than relying mainly on proxy
labels.

### States and actions

- Reuse the diverse donor/trajectory generator and corrected bit primitives.
- Select at least 1,024 parent states across all density/depth niches and
  trajectory families.
- Generate four candidates per parent using a mixture of random Top-k flips,
  signed region operations, elite perturbations, and current heuristic actions.
- Exact-score at least 4,096 candidates with the release Rust batch scorer.
  Heavy parallel CPU generation is acceptable; scoring is not a model-training
  loop bottleneck.
- Store parent index, candidate atlas, flip mask, exact size, exact delta,
  trajectory family, niche, and deterministic action seed.
- Use safetensors for tensor data and the existing validated canonical JSON
  writer for metadata. No pickle files.

Split complete trajectories into 70% train, 15% validation, and 15% test before
model training. Keep exact-scoring work deterministic and collect scores by
index. Report positive/negative/neutral delta counts in every split; do not
claim exact learning if positives remain too sparse.

### Font representation

Use a shared glyph encoder instead of only handcrafted summary features:

```text
input glyphs:       [6953, 1, 8, 8]
Conv 1→16, 3×3     + SiLU
Conv 16→32, 3×3    + SiLU
flatten            32×8×8 = 2048
linear 2048→64
pool mean + max    over glyphs
concatenate        128-dimensional font embedding
```

The embedding is computed once per training/evaluation pass. Backpropagation
through mean/max pooling is allowed during pretraining; it may be cached and
frozen during policy-gradient rollouts for speed.

## Initialization model

The initializer produces diverse, nonempty spatial atlases, not an MLP bitmap
or a single memorized elite.

```text
font embedding 128
latent z        32 dimensions, standard normal
niche embedding 16 dimensions
      ↓
MLP to 4×4×64
      ↓
spatial decoder at 4, 8, 16, 32, and 64 pixel scales
      ↓
per-pixel atlas score [B, 1, 64, 64]
+ ink-budget logits [B, 8]
```

Decoder properties:

- Nearest-neighbor upsampling followed by 3×3 convolutions
- Channels 64 → 48 → 32 → 24 → 16
- Two residual blocks per scale, GroupNorm + SiLU
- FiLM modulation from font embedding + latent z at each scale
- Ink budgets {64, 128, 256, 512, 1024, 1536, 2048, 3072}

At inference, sample budget and then exactly that many atlas pixels using
Gumbel-Top-k. This gives controlled density and eliminates both empty and
unbounded initial states.

Initialization loss:

- Unclamped atlas BCE against a niche-diverse elite archive
- Budget cross-entropy against elite ink counts
- A load-balancing loss across density/depth niches
- Latent diversity loss evaluated on independent z samples

No clamped probabilities or single fixed target atlas.

## Noise actor

The actor is a conditional policy over discrete mutations, not a Bernoulli
field trained independently per pixel.

### Inputs

```text
current atlas      [B, 1, 64, 64]
font embedding     128
step embedding     16
budget context     8 (remaining exact-evaluation budget)
```

The original trajectory initializer is not an input.

### Spatial body

Use a residual/dilated U-Net:

- Encoder channels 16 → 32 → 64 → 96 at 64, 32, 16, and 8 pixel scales
- Two residual 3×3 blocks per scale, GroupNorm + SiLU
- Dilation 1 in the first bottleneck block and dilation 2 in the second
- Decoder skips from each encoder scale
- FiLM conditioning from font + step + remaining-budget embeddings at every
  scale
- Global mean + max pooling in the bottleneck for the Stop and budget heads

### Heads

```text
stop_logit        [B, 1]
budget_logits     [B, 9]  for {1,2,4,8,16,32,64,128,256}
flip_scores       [B, 1, 64, 64]
```

At inference:

1. Sample Stop with its own Gumbel variable. Stop ends the trajectory without
   changing the atlas.
2. Otherwise sample k from the budget categorical distribution.
3. Add independent Gumbel noise to all flip scores and select exactly k
   distinct pixels with hard Top-k.
4. XOR the hard mask into the atlas.

For supervised training, use relaxed Top-k with a straight-through hard
forward mask, annealing temperature from 1.0 to 0.2. Stop prevents the actor
from being forced to make a harmful move after no useful action remains.

## Critic

Use a smaller spatial encoder with the same atlas/font conditioning and three
outputs:

1. Exact encoded-size regression in normalized units (`bytes / 4096`)
2. Pairwise size ranking within candidates from the same parent
3. State value for the actor baseline

Losses:

- Huber loss for exact size
- Pairwise logistic ranking loss for every train pair with a known size order
- Huber value loss for observed rollout returns

The critic never determines the final winner. Exact Rust scoring remains the
only acceptance oracle.

## Training procedure

### Stage A: supervised pretraining

- Train the initializer on diverse elite atlases and budget labels.
- Train the critic on the full exact-scored corpus, with a held-out trajectory
  split.
- Pretrain the actor on **relative preferences** between candidates from the
  same parent, not on marginal per-pixel probabilities:
  - Budget categorical loss using the actual flip count
  - Relaxed Top-k subset loss against the target flip set
  - Pairwise policy-preference loss weighted by exact improvement
- Include degraded and neutral candidates so the critic and preference model
  see the full ranking, not only successful mutations.

### Stage B: active policy-gradient search

Run parallel rollouts on the fixed font:

1. Sample a population from the initializer.
2. At each step, sample Stop or a Top-k action for every active trajectory.
3. Score the new atlases in one Rust batch.
4. Reward exact improvement, normalized as
   `(size_before − size_after) / 64`, plus a terminal bonus for a new global
   best and a small explicit Stop penalty only when no progress has occurred.
5. Update the actor with REINFORCE using the critic value as baseline.
6. Update the critic from observed exact returns.

Start with at least 16 rollouts per update and 32 maximum actions per rollout.
Proxy reward is excluded from this stage. If gradient updates are unstable,
freeze the actor and gather more exact preference data before increasing model
capacity.

## Anti-collapse and anti-overfit checks

Measure all of the following on held-out trajectories:

- Stop-rate and budget histogram; zero-size action outside Stop is impossible
- Within-state sample Jaccard and across-state sample Jaccard
- Mean/median flips per non-Stop action, guaranteed by the budget head
- Ink trend across rollouts, including both empty and runaway-growth detection
- Number of unique states per exact evaluation budget
- Critic Spearman correlation and pairwise ranking accuracy on untouched
  trajectories

The policy is considered collapsed if it always Stops, always chooses one
budget, produces nearly identical masks across states, or degenerates into an
ink-clearing or ink-flooding attractor. Exact-size improvement without a
non-collapsed policy does not justify tracking weights.

## Deterministic inference

- Store weights only in safetensors.
- Compute logits on MPS when useful, but perform categorical sampling, Gumbel
  generation, Top-k selection, XOR, and final candidate ordering with explicit
  seeded CPU operations.
- Derive each trajectory/action seed from run seed, trajectory index, and step.
- Never let thread scheduling or MPS floating-point reduction order determine a
  hard mask.
- Re-encode the returned atlas through the checked Rust parser and verify every
  glyph before claiming a win.

## Evaluation

Use matched exact-evaluation budgets for:

1. Random initialization + random Top-k noise
2. Learned initialization + random Top-k noise
3. Random initialization + learned actor
4. Learned initialization + learned actor

Include the corrected v1/v2 results as historical baselines, not as validation
data. Report best exact size, exact evaluations, wall time, critic ranking,
unique-state count, policy diversity, and collapse checks for at least three
run seeds.

Gates for retaining weights in LFS:

- Strict improvement over the 39,765 B parts floor on the held-out evaluation,
  reproduced across at least three seeds
- No Stop/empty/flood/fixed-mask collapse
- Deterministic regeneration from tracked weights and seed

A smaller result only on training trajectories, a proxy improvement, or a
larger model with the same failure mode is a negative result.

## Test strategy

Unit tests must cover:

- Pack/unpack roundtrips and bit orientation
- Exact Top-k cardinality and no duplicates for every budget
- Stop semantics and deterministic hard inference
- Relaxed Top-k gradient flow and straight-through forward cardinality
- No empty action outside Stop
- Trajectory-split leakage prevention
- Critic ranking and actor preference losses
- Empty-atlas and runaway-ink safeguards
- Worker-count determinism
- Dataset and metadata refusals
- Safetensors roundtrip

Move real training and large exact-scoring runs to explicitly ignored probes
or separate commands. Keep ordinary Python test scenarios below 20 seconds,
remove warnings, and do not hide slow integration tests inside the default
suite.

## Implementation boundaries

The implementation agent should add v3 modules/tests alongside the existing
code rather than changing the Rust scorer or rewriting v1/v2. Reuse validated
binary/scoring/result I/O and corrected trajectory primitives. Suggested module
split:

- `models_v3.py`: font encoder, spatial initializer, actor, critic
- `sampling_v3.py`: categorical, Gumbel-Top-k, Stop, deterministic inference
- `dataset_v3.py`: exact transition corpus and trajectory splits
- `train_v3.py`: pretraining, active search, ablation evaluation
- `tests/test_*v3.py`: focused unit and small integration tests

The agent implements this design; it does not choose a different objective,
remove Stop, restore independent Bernoulli actions, or substitute proxy reward
for exact reward. Any necessary deviation returns to the main agent first.
