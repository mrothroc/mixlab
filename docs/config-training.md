# Config: Training

Training settings live under the top-level `training` object. This page
summarizes the major groups; use [config-reference.md](config-reference.md) for
exact defaults and validation rules.

## Basic Shape

```json
{
  "training": {
    "steps": 1000,
    "batch_tokens": 1024,
    "lr": 0.0003,
    "seed": 1,
    "objective": "causal"
  }
}
```

## Objectives

| `training.objective` | Use case |
|------|---------|
| `"causal"` | Standard next-token LM training. Default. |
| `"mlm"` | Masked language modeling on selected input positions. |
| `"mntp"` | Masked next-token prediction without target leakage. |
| `"hybrid"` | Per-batch mix of causal and MLM/MNTP secondary objective. |
| `"block_diffusion"` | Block-wise masked diffusion training. |
| `"multihead"` | Shared-trunk training with named scorer, denoiser, or auxiliary heads. |
| `"classification"` | Native sequence-level single-label classification over labeled sequence shards. |

Masked objectives use MLM fields such as `mlm_mask_prob`,
`mlm_mask_token_id`, replacement probabilities, and hybrid fields such as
`hybrid_clm_fraction` and `hybrid_secondary_objective`.

Multihead configs use `training.heads`, `export_head`, optional
`diffusion_head`, and optional auxiliary settings such as `training.rtd` and
`training.minimal_pair`. They are intended for recipes such as an MNTP/BERT-MLM
scorer head plus a native block-diffusion denoiser, ELECTRA-style RTD detector,
or native energy/ranking head over the same trunk.

Classification configs use `training.classification`:

```jsonc
"training": {
  "objective": "classification",
  "classification": {
    "num_labels": 2,
    "pooling": "last",
    "classifier_dropout": 0.1,
    "bias": true
  }
}
```

`pooling` defaults to `"mean"` for a fully bidirectional `plain` stack and
`"last"` for causal, recurrent, SSM, or mixed stacks. Both modes ignore
padding: mean pooling divides by the number of valid tokens and last pooling
selects the final non-padding token. The classifier is a linear projection
trained jointly with the backbone; `bias` defaults to `true` and may be
disabled for bias-free reference recipes. V1 supports single-label
cross-entropy only and requires a labeled one-record-per-row dataset whose
manifest `task.num_labels` matches the config.

The classifier follows the model-wide `weight_init` policy. Omission uses the
historical Xavier-uniform default. Set `weight_init: "pytorch_linear"` when a
reference recipe expects `torch.nn.Linear.reset_parameters()`; this uses
`model_dim` as fan-in for both the classifier projection and optional bias.
That legacy policy does not cover plain attention/FFN matrices. Use
`weight_init: "pytorch_linear_all"` to cover all ordinary built-in affine
weights and paired biases while retaining specialized initializers. Optional
`position_embedding_init_std` and `cls_token_init_std` set independent normal
initialization for learned absolute positions and the CLS token. See
[initialization policies](config-reference.md#training) and the
[ViT initialization example](../examples/vit_pytorch_init.json).
Set `training.classification.classifier_dropout: 0` explicitly to disable
classifier dropout; only omission inherits `hidden_dropout`.

Classification with an external `linear_frames` or `discrete_codebooks` input
adapter may set `blocks: []` to train a pure representation probe. The forward
is adapter, optional final norm, pooling, then classifier. Token-embedding
classification and every language-model objective continue to require at
least one block. Specify `pooling` explicitly for an empty stack.

### Length-bucketed classification

Variable-length continuous-frame and discrete-codebook datasets can avoid
running every record at the corpus-wide padded width:

```jsonc
"training": {
  "objective": "classification",
  "batch_tokens": 6144,
  "length_buckets": [256, 384, 512, 768, 1024, 1792]
}
```

Each record is assigned to the smallest bucket that contains its valid length.
`batch_tokens` is a ceiling in this mode: bucket width `T` uses
`B = floor(batch_tokens / T)`, so effective tokens are `B*T` and may be below
the configured ceiling. To reproduce a fixed-record-count data loader instead,
set `batch_size` in place of `batch_tokens`:

```jsonc
"training": {
  "objective": "classification",
  "batch_size": 2,
  "length_buckets": [256, 384, 512, 768, 1024, 1792]
}
```

Every bucket then uses exactly two rows and the token count varies as `2*T`.
`batch_size` and `batch_tokens` are mutually exclusive, and `batch_size` is
available only with length bucketing. Full bucket batches stay homogeneous;
remainders are combined across buckets and shards so an epoch takes exactly
`ceil(records / batch_size)` steps. Only the final corpus remainder receives
masked filler rows.

Bucket visits and within-shard record order are
deterministic from `training.seed`; fixed-shape programs are cached per `(B,T)`
and share one weight set. Final partial bucket batches duplicate a harmless row
for shape stability and mask those filler rows out of classifier loss and
metrics, so records are not dropped.

A single bucket equal to `seq_len` with a divisible token budget, or with a
fixed `batch_size`, takes the
legacy fixed-shape loader and loss path exactly. This makes bucketing a strict
no-op for fixed-length reproduction runs.

A runnable recipe lives in
[`examples/continuous_s4d_length_bucketed_classification_tiny.json`](../examples/continuous_s4d_length_bucketed_classification_tiny.json).

Codebook shards already carry valid lengths. Continuous arrays should provide
an integer `lengths: [N]` member in `.npz` input or use
`mixlab -mode prepare -length-file row_lengths.tsv`; older continuous shards
remain readable but are treated as fully valid and cannot benefit from shorter
buckets. A record longer than the largest bucket fails at loader startup.
Length bucketing is currently incompatible with BatchNorm and is not available
for language-model objectives.

## Optimizers

| `training.optimizer` | Behavior |
|------|----------|
| omitted / `"muon"` | Muon-style matrix optimization plus AdamW for other groups. |
| `"adamw"` | AdamW for all supported groups. |
| `"lamb"` | LAMB for all parameter classes. |
| `"sgd_coupled"` | [Paired-grid SGD](paired-grids.md#coupled-sgd) with coupled kernel decay and explicit role multipliers. |

Optimizer-group overrides such as embedding, matrix, scalar, and head learning
rates/weight decay are documented in the full reference.

LAMB caps its per-tensor trust ratio at `lamb_trust_ratio_cap` (`10.0` by
default) to avoid post-warmup amplification when an update norm becomes very
small. Set `lamb_trust_ratio_cap: 0` only when intentionally testing uncapped
LAMB behavior.

## Learning-Rate Schedules

For paired grids, [`grid_epoch_decay`](paired-grids.md#coupled-sgd) can
replace the step schedule with an inclusive, epoch-based log schedule.

For a plain cosine recipe that anneals to zero, set `warmup_steps: 0`,
`hold_steps: 0`, and `min_lr_fraction: 0` explicitly. Omitted floor settings
retain the legacy 10% cosine endpoint (1% with warmdown). A positive fraction
sets the cosine endpoint, e.g. `0.001` with peak LR `1e-4` targets `1e-7`.
The endpoint is reached at `lr_schedule_steps` (or `steps` when omitted);
the final optimizer update at index `steps - 1` is slightly above it when
training and schedule horizons match. Warmup is not subject to the floor.

Compatibility note: explicit zero previously selected the legacy floor;
it now means zero, including warmdown. Omitted settings and positive values
are unchanged. Resumable checkpoints replay their saved schedule rather than
retroactively changing it; use a new run to adopt a different floor.

Omitting `lr_schedule` keeps Mixlab's existing step-driven warmup, hold, and
cosine schedule unchanged. Classification recipes that need validation-driven
annealing can opt into NewBob:

```jsonc
"training": {
  "objective": "classification",
  "lr": 0.0002,
  "lr_schedule": "newbob",
  "newbob": {
    "annealing_factor": 0.9,
    "improvement_threshold": 0.0025,
    "patient": 0,
    "metric": "val_error_rate"
  },
  "val_every_steps": 25314,
  "val_examples": 0
}
```

Configured validation runs after each completed `val_every_steps` optimizer
updates and once at the final update. `val_examples: 0` evaluates the full
finite validation split; a positive value evaluates an exact deterministic
prefix. This path is independent of progress logging and replaces the legacy
10-batch monitoring sample only for configs that opt into it.

NewBob compares each lower-is-better metric to the immediately previous
observation. The first observation does not anneal. When relative improvement
is below `improvement_threshold`, `patient: 0` changes the learning rate
immediately; larger patience values delay the change by exactly that many bad
observations. NewBob is classification-only in v1 and cannot be combined with
phases or the cosine warmup/hold/warmdown fields.

Periodic resumable checkpoints preserve the current learning rate, previous
metric, and patience counter. The `-val-every` CLI flag and
`MIXLAB_VAL_EVERY` environment variable remain run-level cadence overrides;
they do not change the configured validation example count.

### Choosing an optimizer for architecture comparison

Muon only orthogonalizes 2D weight matrices; biases, norms, gains, embeddings, and
the output head stay on AdamW (hence the separate `matrix_lr` vs
`embed_lr`/`head_lr`/`scalar_lr` groups). Its benefit is therefore uneven across
architecture families, which matters when the optimizer is a variable in an
experiment rather than a fixed choice:

- **Within one family** (transformer vs transformer): prefer Muon, tuned once on a
  reference config and applied identically. It usually gives the best loss per unit
  of compute, so architecture differences surface sooner and the result transfers
  to how a real pretraining run would be optimized.
- **Across dissimilar families** (attention vs SSM/hybrid blocks such as
  `mamba3-canonical`, `gated_deltanet`, `hgrn2`, or a `parallel_group`): hold the
  optimizer fixed and use **AdamW as the neutral baseline**. Much of an SSM/recurrent
  block's parameters are gates and small projections that Muon treats differently, so
  Muon can favor one family for optimizer-interaction reasons rather than intrinsic
  architecture quality. Re-run the top one or two candidates under Muon afterward to
  confirm the ranking holds and to get the better absolute number.

Whichever you choose, apply the same optimizer and tuning protocol to every
candidate. An untuned optimizer — Muon especially, since its learning-rate scale
differs from AdamW's — will change rankings faster than the architecture differences
you are trying to measure.

## Auxiliary Training Features

| Field | Purpose |
|------|---------|
| `distillation` | In-training fixed-teacher ensemble distillation for causal and masked vocab objectives. |
| `data2vec` | EMA self-distillation for masked objective paths. |
| `rtd` | ELECTRA-style replaced-token detection auxiliary for multihead training. |
| `minimal_pair` | Clean/corrupt pair data for native energy ranking or MLM/MNTP span-PLL scorer regularization. |
| `invariance` | Structured two-view symmetric-KL consistency loss for masked vocab predictions. |
| `pll_margin` | Directional paired annotated-span PLL margin auxiliary for masked vocab predictions. |
| `word_structural_objective` | StructBERT-style local shuffle reconstruction for MLM/MNTP vocab heads. |
| `mlm_mask_unit`, `mlm_mask_unit_schedule` | Token or tokenizer-derived whole-word MLM selection, optionally changed at fixed steps. |
| `mtp` | Parameter-free multi-token prediction auxiliary loss. |
| `first_byte_mask` | First-byte masked loss path. |
| `attention_segment_mask` | Block-diagonal segment attention for packed training sequences. |
| `reverse_complement_prob` | Deterministic per-segment or per-framed-row DNA augmentation for manifest-backed FASTA datasets. |
| `swa_start`, `swa_decay`, `swa_interval` | SWA/EMA averaged checkpoint accumulation. |

Compatibility is intentionally explicit. Some features are training-only and
are rejected by export paths until they have defined inference semantics.
`training.distillation` is training-only and can target causal, MLM, MNTP, and
compatible hybrid masked steps. Masked distillation runs teachers on the same
masked inputs as the student and reduces KL only over masked loss rows; set
`loss_weight_kl: 0` and `loss_weight_ce: 1` for a graph-identical no-KD
control.

Top-level `rc_equivariant: true` is an architectural DNA alternative to
`training.reverse_complement_prob`. It evaluates both orientations with shared
weights on every step, so the two fields are mutually exclusive. See
[Config: Model Basics](config-model.md#dna-reverse-complement-equivariance).
Minimal-pair JSONL can be validated or compiled to `.mpair` shards with
`mixlab -mode prepare-pairs`; set `training.minimal_pair.source: "bin"` to use
the compiled artifact. The default `score_source: "energy_scalar"` trains a
native energy head. Set `score_source: "mlm_span_pll"` with
`energy_aggregation: "differing_span"` to add an exportable MLM/MNTP scorer
regularizer that ranks clean/corrupt pairs by masked-span pseudo-log-likelihood.

`word_structural_objective` is training-only and does not add weights or change
HF export/scoring. Omit it or set `enabled:false` for exact disabled parity.
`loss_weight:0` keeps the input shuffle active and only removes the auxiliary
loss contribution, which is useful as a corruption-only ablation.

Whole-word MLM masking changes host-side position selection, not replacement
probabilities or model weights. `mlm_mask_unit: "whole_word"` requires a
supported SentencePiece/Metaspace, ByteLevel BPE, or WordPiece
`tokenizer.json` next to the training shards. A categorical
`mlm_mask_unit_schedule` can switch between `whole_word` and `token` at fixed
zero-based steps. It applies only to MLM paths; MNTP and diffusion masking keep
their existing semantics.

`training.invariance` is a training-only, corpus-owned consistency objective for
MLM/MNTP models and multihead configs whose export head is MLM/MNTP. It samples
explicitly annotated view pairs, masks one annotated position in each view, and
adds `weight * 0.5 * (KL(P_a || P_b) + KL(P_b || P_a))` to the normal task loss.
The pair records must keep the annotated target token unchanged across both
views; Mixlab does not infer spans or learn a nuisance detector. For numerical
stability, probability tails below `1e-8` are floored and renormalized before
the divergence, bounding only collapsed-tail contributions. Use
`source: "file"` (the default) to auto-detect JSONL or a compiled pair binary,
`loss: "sym_kl"`, and `target: "masked_position"`. `batch_fraction` defaults
to `0.25`. `skip_token_ids` optionally excludes tokenizer special IDs from
annotated targets; `mlm_mask_token_id` is always excluded. Set `weight: 0` for an exact no-op: Mixlab loads no pair artifact,
declares no extra graph input, and produces the baseline graph and loss path.

```jsonc
"training": {
  "objective": "mlm",
  "mlm_mask_token_id": 103,
  "invariance": {
    "source": "file",
    "path": "data/invariance_pairs.bin",
    "loss": "sym_kl",
    "weight": 0.1,
    "batch_fraction": 0.25,
    "target": "masked_position",
    "skip_token_ids": [0, 1, 2]
  }
}
```

`training.pll_margin` is a training-only paired ranking objective for MLM,
MNTP, or a multihead masked export head. Each pair supplies preferred and
contrast views plus an unchanged annotated target span. Mixlab masks that span
in both views, computes stable span PLL values with `log_softmax`, and adds
`weight * (softplus(margin - (pll_pos - pll_neg)) + anchor_weight * -pll_pos)`.
The ordinary MLM/MNTP loss mask is cleared on selected pair rows: the contrast
view is input context only, while the explicit positive-view anchor prevents a
trivial decrease of both scores. `weight: 0` is an exact no-op with no pair-file
load, graph input, or additional RNG use. It is intentionally incompatible in
v1 with other batch-mutating pair auxiliaries.

```jsonc
"training": {
  "objective": "mntp",
  "mlm_mask_token_id": 103,
  "pll_margin": {
    "source": "file",
    "path": "data/pll_margin_pairs.bin",
    "margin": 1.0,
    "weight": 0.1,
    "anchor_weight": 0.5,
    "batch_fraction": 0.25,
    "target": "annotated_span",
    "skip_token_ids": [0, 1, 2]
  }
}
```

`weight` defaults to `0.1`. The paired anchor is intentionally sharp before a
from-scratch masked model has learned its target span, so start with the
default for high-learning-rate recipes and raise it only while monitoring
`pll_margin_loss`, `pll_margin_loss_anchor_loss`, and the primary loss. An
explicit `weight: 1.0` remains available for recipes that have been tuned for
it. The native loss excludes a pair if either auxiliary sequence contains a
non-finite token-logit row and bounds its auxiliary logit input before
log-softmax. Its analytical backward computes the log-softmax/ranking gradient
directly and bounds each auxiliary token-logit gradient to `[-1,1]`; this bound
is applied before the model-wide gradient clip.

## Validation And Logging

Use `val_every_steps`, early-stop fields, and target validation loss settings
in the config for repeatable runs. CLI flags such as `-log-every`,
`-val-every`, and `-eval-after-train` are run-level overrides; see
[cli-train.md](cli-train.md).
