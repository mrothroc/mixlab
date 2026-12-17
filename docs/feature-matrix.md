# Feature Matrix

This page is a routing map, not a replacement for validation. Use
`mixlab -mode validate -config model.json` against the installed Mixlab version
before starting a run. Exact defaults and rejected combinations live in the
[configuration reference](config-reference.md); Hugging Face details live in
the [HF support matrix](hf-export-support-matrix.md).

## Workflows

| Workflow | Native support | Main command | Notes |
|----------|----------------|--------------|-------|
| Dense grid regression | Native training and PyTorch state export | `prepare -input-format grid`, `arch`, `eval`, `predict-grid`, `export-torch-state` | Fixed NHWC convolution graphs, masked MSE, full-split RMSE, D4 augmentation, named warm starts/freezing, exact resume, explicit weight/layout mapping. No HF model export or distributed grid training. See [grid guide](dense-grid.md). |
| Paired binary grids | Native training and prediction | `prepare -input-format grid`, `arch`, `eval`, `predict-grid` | Two fixed image inputs, graph-sized binary logits, spatially weighted BCE, native checkpoint replay. No D4, vector inputs or model export. See [paired grids](paired-grids.md). |
| Config validation | Yes, no GPU required | `mixlab -mode validate -config model.json` | Parses defaults, validates combinations, and builds IR. |
| Parameter/compute inspection | Yes, no GPU required | `mixlab -mode count -config model.json` | Reports unique/active parameters, memory, IR ops, and estimated FLOPs. |
| Text/JSONL preparation | Yes | `mixlab -mode prepare` | Produces tokenizer, shards, and a dataset manifest. |
| Per-record text framing | Yes | `mixlab -mode prepare -frame-per-record` | One BOS/EOS/PAD-framed record per sequence row. |
| Labeled sequence preparation | Yes | `mixlab -mode prepare -label-field` / `-label-file` | Writes atomic labeled sequence shards and task metadata. |
| FASTA preparation | Yes | `mixlab -mode prepare -input-format fasta` | Produces record-oriented nucleotide shards by default, or recurrent-compatible token streams with `-nucleotide-framing stream`. |
| Continuous feature preparation | Yes | `mixlab -mode prepare -input-format continuous` | Ingests float `.npy`/`.npz` `[N,T,F]` arrays plus row-index label TSV and writes atomic continuous classification shards. |
| Discrete codebook preparation | Yes | `mixlab -mode prepare -input-format codebooks` | Ingests integer `.npy`/`.npz` `[N,T,Q]` codec arrays, validates IDs against an explicit codebook vocabulary, and writes atomic labeled shards with optional valid lengths. |
| Training and races | Yes | `mixlab -mode arch` / `arch_race` | Periodic checkpoints can be resumed with `-resume`. |
| Native evaluation | Yes | `mixlab -mode eval` | Supports loss plus optional aligned logprob, rank, uncertainty, and logits exports. |
| Causal generation | Yes | `mixlab -mode generate` | Supports batching, deterministic seeds, sequence vocabularies, and grammar constraints. |
| Diffusion generation/scoring | Yes | `generate-diffusion` / `score-diffusion` | Requires a block-diffusion objective or selected diffusion head. |
| RTD scoring | Yes | `mixlab -mode score-electra` | Scores `P(original)` from a native RTD detector head. |
| Energy/PLL scoring | Yes | `mixlab -mode score-ebm` | Supports native energy, differing-span PLL, dependent-window PLL, and full-sequence PLL. |
| Hugging Face export | Gated by model surface | `export-hf`, then `parity` | Unsupported features fail explicitly; see the HF support matrix. |

## Managed Cluster Hosting

| macOS path | Startup | Evidence and limits |
|---|---|---|
| **GUI approval / per-user LaunchAgent (recommended)** | Signed `mixlab-cluster ROLE install`; Local Network approval with a logged-in GUI session | Physical two-Mac managed-training acceptance. Stops at logout; returns after GUI login, not before login. A new build may need approval again. |
| Administrator allowlist / manual headless SSH (alternative) | Administrator destination CIDRs and one restart; existing foreground commands with `nohup`, explicit file-backed provisioning | Qualified macOS 27.0.1 VM evidence, **not verified on a physical Mac**. Physical reboot gate waived, not passed. No restart survival, boot-time daemons, pre-login behavior, sleep/wake recovery or FileVault unlock promise. |

See [hosting choices](cluster-services.md#macos-hosting-choices),
[headless setup](cluster-headless.md) and [spike D/E evidence](cluster-network-evidence.md).
The exemption is system-wide for every program, not a Mixlab-only grant; it
does not replace inbound firewall rules or mTLS. Detached roles remain ordinary
user processes. The physical reviewer acceptance ran GUI-approved LaunchAgents
managed over SSH. It did not exercise detached manual roles or the allowlist,
which rest on the VM evidence alone.
Root brokers, SSH tunnels and new manual lifecycle APIs are not included.

## Objectives And Heads

| Feature | Training | Native eval/scoring | Native generation | HF export | Starting point |
|---------|----------|---------------------|-------------------|-----------|----------------|
| Causal LM | Yes | Next-token eval | Causal generation | Causal LM | [plain_3L.json](../examples/plain_3L.json) |
| MLM | Yes | Masked eval and full-sequence PLL | No causal semantics | Masked LM on supported trunks | [mlm_tiny.json](../examples/mlm_tiny.json) |
| MNTP | Yes | Masked eval and same-position PLL scoring | No causal semantics | Masked LM on supported trunks | [distillation_mntp_tiny.json](../examples/distillation_mntp_tiny.json) |
| Causal + masked hybrid | Yes | Concrete-objective eval; causal validation | Causal path | Causal and masked surfaces when supported | [hybrid_tiny.json](../examples/hybrid_tiny.json) |
| Block diffusion | Yes | Native PLL scoring | Native diffusion generation | Pure diffusion is native-only | [block_diffusion_tiny.json](../examples/block_diffusion_tiny.json) |
| Multihead | Yes | Selected native scorer/detector/denoiser | Selected diffusion head | Exports only `export_head` | [multihead_mntp_diffusion_tiny.json](../examples/multihead_mntp_diffusion_tiny.json) |
| Sequence classification | Yes | Loss, accuracy, MCC, macro-F1, binary AUROC | No | Trained classifier export is supported on HF-covered custom-code backbones; gated mixers such as Gated DeltaNet remain explicit errors | [sequence_classification_gated_deltanet_tiny.json](../examples/sequence_classification_gated_deltanet_tiny.json) |
| Continuous sequence classification | Yes | Same native classification metrics | No | CLS head/middle/tail supports bidirectional attention, canonical Mamba-3, Gated DeltaNet, and S4D natively. HF supports existing S4D/attention exports; recurrent gates and padding restrictions still apply. A matching continuous manifest is required for training. | [S4D reference](../examples/continuous_s4d_lra_image_reference.json), [CLS attention](../examples/cls_frames_classifier.json) |
| Image patch classification | Yes, crop/flip in the loader | Unaugmented full-image records | No | `linear_patches` adds geometry and optional learned XY; tokenizer-free HF export follows supported backbone restrictions. | [Patch classifier](../examples/linear_patches_classifier.json), [guide](image-patches.md) |
| Discrete multi-codebook classification | Yes | Same native classification metrics | No | Native-only in v1. Uses shared offset embeddings plus codebook-attention or mean fusion; a matching codebook manifest is required. | [discrete_codebooks_gated_deltanet_classification_tiny.json](../examples/discrete_codebooks_gated_deltanet_classification_tiny.json) |
| DNA RC-equivariant MLM/classification | Yes | Native masked eval or classification metrics | No | Native-only in v1; no extra weights, approximately 2x backbone compute | [Augmented control](../examples/nucleotide_dna_rc_augmented_classification_tiny.json), [equivariant](../examples/nucleotide_dna_rc_equivariant_classification_tiny.json) |
| RTD detector | Multihead auxiliary | `score-electra` | No | Detector and generator are skipped | [multihead_mntp_rtd_tiny.json](../examples/multihead_mntp_rtd_tiny.json) |
| Native energy head | Multihead auxiliary | `score-ebm` | No | Energy head is skipped | [multihead_mntp_energy_tiny.json](../examples/multihead_mntp_energy_tiny.json) |
| MLM/MNTP span-PLL ranking | Multihead auxiliary | `score-ebm` | No | Scorer exports normally | [multihead_mntp_span_pll_ranking_tiny.json](../examples/multihead_mntp_span_pll_ranking_tiny.json) |

## Training-Time Features

| Feature | Runtime effect | Required artifact or restriction | Guide/example |
|---------|----------------|----------------------------------|---------------|
| Fixed-teacher distillation | Adds CE + teacher KL | Teacher configs/checkpoints; supported causal or masked objectives | [Causal](../examples/distillation_tiny.json), [masked](../examples/distillation_mntp_tiny.json) |
| Data2Vec | Adds EMA hidden-target loss | Masked objective path; correctness-first CPU EMA refresh | [data2vec_hybrid_tiny.json](../examples/data2vec_hybrid_tiny.json) |
| Minimal-pair energy/PLL | Adds paired ranking rows | JSONL or compiled pair artifact | [Training guide](config-training.md#auxiliary-training-features) |
| Invariance | Adds two-view symmetric KL | Annotated pair artifact; MLM/MNTP path | [invariance_mlm_tiny.json](../examples/invariance_mlm_tiny.json) |
| PLL margin | Adds annotated-span ranking loss | Annotated pair artifact; use conservative weight defaults | [pll_margin_mlm_tiny.json](../examples/pll_margin_mlm_tiny.json) |
| Word structural objective | Shuffles local spans and reconstructs originals | MLM/MNTP vocab head | [word_structural_mlm_tiny.json](../examples/word_structural_mlm_tiny.json) |
| Whole-word masking curriculum | Changes host-side mask selection | Compatible `tokenizer.json` beside shards | [mlm_wwm_curriculum_tiny.json](../examples/mlm_wwm_curriculum_tiny.json) |
| Segment attention masking | Blocks cross-segment attention | Boundary token or manifest-backed record segments | [packed_segment_mask_tiny.json](../examples/packed_segment_mask_tiny.json) |
| Reverse-complement handling | Augmentation or exact shared-backbone RCPS | Manifest-backed DNA vocabulary; augmentation supports packed records and framed nucleotide streams; the two modes are mutually exclusive | [RC-equivariant classifier](../examples/nucleotide_dna_rc_equivariant_classification_tiny.json) |
| Character, bigram, trigram features | Adds token-derived embedding channels | Character features require `char_features.bin` | [char_features_plain.json](../examples/char_features_plain.json) |
| SWA/EMA checkpoints | Writes live and averaged weights | Configure start, decay, and interval | [swa_ema_tiny.json](../examples/swa_ema_tiny.json) |
| BatchNorm running statistics | Native fixed-shape classification on core/FFN, S4D, canonical Mamba-3, and Gated DeltaNet outer norms | Affine pre-norm only; recurrent mixer-internal norms remain canonical; padded records, recurrence, SWA, eval TTT, and HF export are gated | [S4D reference](../examples/continuous_s4d_batchnorm_reference_tiny.json), [Mamba comparison arm](../examples/continuous_mamba3_batchnorm_comparison_tiny.json) |
| Bidirectional recurrent mixing | Shared-weight forward/backward Mamba-3 canonical or Gated DeltaNet; established dual-C S4D path | Classification, MLM, or MNTP only; packed segments and causal objectives reject | [sequence_classification_bidirectional_mamba3_tiny.json](../examples/sequence_classification_bidirectional_mamba3_tiny.json) |

Training-only features do not run during native generation or ordinary HF
inference unless the exported model surface explicitly requires their weights.
The config validator is authoritative for combinations.

## Architecture Families

| Family | Native training/inference | HF status |
|--------|---------------------------|-----------|
| `plain` attention and FFN/MoE blocks | Broad support | Broad but feature-gated support |
| DeBERTa and differential `plain` variants | Native causal/masked support | Supported combinations have parity coverage |
| `ttt_mlp` | Native causal training and stateful generation | Supported only for cache-safe TTT stacks |
| S4D | Native differentiable FFT convolution on Metal and CUDA; compact causal default plus grouped/trainable-B/bilinear/bidirectional reference path, frequency-scaled poles, learned Sobolev filters, tied dropout, output GLU, and classification norms | Fixed-shape `linear_frames` native classifiers export through the maintained PyTorch FFT path; token models, BatchNorm, padding, and incremental state remain gated |
| HGRN2, mLSTM, RetNet, RWKV, Mamba, Gated DeltaNet | Native correctness-first paths; Gated DeltaNet has a bounded-memory Metal forward/backward scan for `d_k <= 64`, `d_v <= 256` | Generally gated or unsupported |
| Parallel groups, recurrence, U-Net, custom blocks | Native under documented restrictions | Generally unsupported |

Use [config-blocks.md](config-blocks.md) to choose a block family and the
[HF support matrix](hf-export-support-matrix.md) before assuming exportability.
