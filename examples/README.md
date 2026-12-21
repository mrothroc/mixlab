# mixlab Example Configs

Example architecture configs from simplest to most advanced. All configs
support JSONC comments (`//`) for inline documentation.

## Dense Grids

[`grid_paired_tiny.json`](grid_paired_tiny.json) learns a binary response
map from two unequal images. Use the [NumPy data generator](grid_paired_data.py)
and [paired-grid walkthrough](../docs/paired-grids.md) for train, resume and label-free prediction.
[`grid_paired_encoder_tiny.json`](grid_paired_encoder_tiny.json) uses the same
data with a shared convolution and [spatial BatchNorm](../docs/paired-grids.md#shared-encoders).
For [template matching](../docs/paired-grids.md#template-matching), use
[`grid_matching_tiny.json`](grid_matching_tiny.json) with [translated patterns](grid_matching_data.py).
[`grid_matching_conv5.json`](grid_matching_conv5.json) shows a deeper shared
encoder for separate 127x127 and 255x255 RGB inputs.
Use [grid_matching_recipe.py](grid_matching_recipe.py) for either matching
graph with [coupled SGD and epoch decay](../docs/paired-grids.md#coupled-sgd).
For fresh draws, see the [generated-grid walkthrough](../docs/generated-grids.md)
and [NumPy worker](grid_generated.py).

[`grid_vectors_tiny.json`](grid_vectors_tiny.json) combines a one-pixel map with
a per-record scalar (`input_adapter.vector_dim: 1`). Prepare aligned float32
`vectors` arrays for every split; see [per-record vectors](../docs/dense-grid.md#per-record-vectors).

[`grid_regression_tiny.json`](grid_regression_tiny.json) is a native convolutional
dense-regression example. It uses record batches and grid manifests, not token
shards. See [the prepare/train/eval/predict workflow](../docs/dense-grid.md).
[`grid_group_norm_tiny.json`](grid_group_norm_tiny.json) adds explicit affine
GroupNorm between convolutions and trains with batch size one.
[`grid_muon_tiny.json`](grid_muon_tiny.json) trains convolution and transposed
convolution kernels with Muon while keeping named input/output kernels on AdamW.
[`grid_aspp_tiny.json`](grid_aspp_tiny.json) uses four parallel dilated
convolutions (1/6/12/18), concatenation and a 1x1 projection on a 32x32 grid.
[`grid_polar_tiny.json`](grid_polar_tiny.json) combines fixed-input polar sampling,
radial/angular convolutions, inverse sampling and full-resolution Cartesian fusion.
It requires two per-record coordinate values; see [polar branches](../docs/dense-grid.md#polar-branches).

[`grid_rectangular_tiny.json`](grid_rectangular_tiny.json) uses 1x9 and 9x1
convolutions with explicit circular/edge padding on a two-channel 8x8 grid.
[`grid_two_stage_1.json`](grid_two_stage_1.json) and
[`grid_two_stage_2.json`](grid_two_stage_2.json) demonstrate joint augmentation,
stable stage inventories, frozen-backbone warm starts, and resumable training.
See [staged grid training](../docs/dense-grid.md#augmentation-and-staged-training).

Full-resolution two-/three-channel [reference U-Net recipes](grid_unet_reference/README.md)
include both stages, exact intermediate shapes, PyTorch state export maps and
upstream licenses. They are architecture/parity fixtures, not claimed benchmark
results; the README records intentional training-protocol differences.

## Quick start

```bash
# Build mixlab with MLX backend
make build

# Run a single-process config
./mixlab -mode arch -config examples/<config>.json \
  -train "data/example/train_*.bin"
```

## Distributed Training

[`distributed_causal.json`](distributed_causal.json) is a small causal AdamW
DDP example with two accumulated microbatches per optimizer attempt. Launch it
with at least two MLX ranks, not as a standalone process. Backend `auto` selects
Metal ring on macOS and NCCL on CUDA/Linux. See the
[distributed guide](../docs/distributed-training.md) for launch, data ownership,
checkpoint/resume, support limits, and firewall requirements.

## Hugging Face export

After training a supported causal core model, export a Hugging Face custom-code directory with:

```bash
./mixlab -mode export-hf \
  -config examples/plain_3L.json \
  -safetensors-load runs/plain_3L/weights.safetensors \
  -export-dir runs/plain_3L/hf \
  -tokenizer-path data/example/tokenizer.json
```

See [../docs/hf-export.md](../docs/hf-export.md) and the [HF export support matrix](../docs/hf-export-support-matrix.md) for supported blocks, gated advanced features, tokenizer artifacts, parity-test setup, and the `trust_remote_code=True` security boundary.

## Grammar-constrained generation

The [`grammars/`](grammars/) directory contains a versioned token-DFA fixture
and a small GBNF fixture for causal constrained decoding. Grammar artifacts are
kept below the top-level example-config directory so config discovery does not
treat them as architectures. See
[Grammar-constrained generation](../docs/grammar-constrained-generation.md).
For large constrained sample sets, use `-grammar-on-incomplete=skip`; Mixlab
will discard non-accepting length-limit attempts under a bounded retry cap.

## SWA/EMA Averaged Weights

Configs can enable averaged weight tracking with `training.swa_start`, `training.swa_decay`, and `training.swa_interval`, or you can override those fields at the CLI:

```bash
./mixlab -mode arch \
  -config examples/swa_ema_tiny.json \
  -train "data/example/train_*.bin" \
  -safetensors runs/swa_ema_tiny/model.safetensors \
  -swa-start 100 \
  -swa-decay 0.99 \
  -swa-interval 5
```

When SWA/EMA weights are populated, Mixlab writes the live final weights to `model.final.safetensors` and the averaged weights to `model.swa.safetensors`. Use the `.swa.safetensors` file with `-mode export-hf -safetensors-load` when you want to publish or evaluate the averaged checkpoint.

## Configs at a glance

| Config | Architecture | Key features |
|--------|-------------|--------------|
| [plain_3L.json](plain_3L.json) | 3-layer transformer | Simplest config — attention + SwiGLU |
| [gqa_8h4kv.json](gqa_8h4kv.json) | GQA transformer | 8 query heads, 4 KV heads |
| [token_blend_plain.json](token_blend_plain.json) | Token blending | Learned adjacent-token gate |
| [bigram_plain.json](bigram_plain.json) | Bigram embedding | Hashed bigram context features |
| [char_features_plain.json](char_features_plain.json) | Char feature embedding | Tokenizer-level ByteLevel char feature channel |
| [packed_segment_mask_tiny.json](packed_segment_mask_tiny.json) | Packed segment masking | Block-diagonal plain attention from a boundary token |
| [nucleotide_dna_causal_tiny.json](nucleotide_dna_causal_tiny.json) | Base-level DNA causal model | Manifest-backed contig packing and deterministic reverse complements |
| [nucleotide_dna_mlm_tiny.json](nucleotide_dna_mlm_tiny.json) | Base-level DNA MLM | Bidirectional base reconstruction with contig isolation |
| [nucleotide_dna_mamba3_canonical_stream_tiny.json](nucleotide_dna_mamba3_canonical_stream_tiny.json) | Base-level DNA canonical Mamba-3 LM | Continuous FASTA stream framing without attention segment masks |
| [nucleotide_dna_rc_augmented_classification_tiny.json](nucleotide_dna_rc_augmented_classification_tiny.json) | RC-augmented DNA classifier | Stochastic reverse-complement control for the matching RCPS recipe |
| [nucleotide_dna_rc_equivariant_classification_tiny.json](nucleotide_dna_rc_equivariant_classification_tiny.json) | RC-equivariant DNA classifier | Shared-weight forward/reverse-complement backbone with invariant mean pooling |
| [sequence_classification_gated_deltanet_tiny.json](sequence_classification_gated_deltanet_tiny.json) | Native sequence classifier | End-to-end single-label classification on a recurrent Gated DeltaNet backbone |
| [sequence_classification_bidirectional_mamba3_tiny.json](sequence_classification_bidirectional_mamba3_tiny.json) | Bidirectional recurrent classifier | Shared-weight forward/backward canonical Mamba-3 with valid-prefix reversal |
| [continuous_mamba3_classification_tiny.json](continuous_mamba3_classification_tiny.json) | Continuous sequence classifier | Float-frame input adapter with a native Mamba3 classification backbone |
| [cls_frames_classifier.json](cls_frames_classifier.json) | CLS attention classifier | Learned class token plus absolute positions for patch/frame classification; input length excludes CLS |
| [cls_recurrent_classifier.json](cls_recurrent_classifier.json) | Bidirectional recurrent CLS classifier | Middle class token with S4D; every record must fill `seq_len`. Not a Vision Mamba reproduction |
| [linear_patches_classifier.json](linear_patches_classifier.json) | Image patch classifier | Geometry-checked projection, learned XY positions, CLS, and training-only crop/flip |
| [continuous_mamba3_batchnorm_comparison_tiny.json](continuous_mamba3_batchnorm_comparison_tiny.json) | BatchNorm mixer comparison arm | Bidirectional canonical Mamba-3 with the same outer pre-norm BatchNorm policy used by reference-style S4D classifiers |
| [continuous_s4d_classification_tiny.json](continuous_s4d_classification_tiny.json) | Continuous S4D classifier | LTI diagonal SSM with an FFT-convolution sequence mixer |
| [continuous_s4d_batchnorm_reference_tiny.json](continuous_s4d_batchnorm_reference_tiny.json) | Reference-style S4D classifier | BatchNorm running statistics plus the opt-in S4D output projection/GLU |
| [continuous_s4d_lra_image_reference.json](continuous_s4d_lra_image_reference.json) | S4D LRA Image reference | Six-layer bidirectional S4D-Lin recipe with PyTorch affine initialization and separate 180k run/200k cosine horizons |
| [continuous_s4d_frequency_tuned_tiny.json](continuous_s4d_frequency_tuned_tiny.json) | Frequency-tuned S4D classifier | Independent pole-frequency scaling and learned Sobolev transfer-function filtering |
| [continuous_s4d_length_bucketed_classification_tiny.json](continuous_s4d_length_bucketed_classification_tiny.json) | Length-bucketed S4D classifier | Skewed-length records trained at four bucket widths instead of one padded width |
| [discrete_codebooks_linear_probe_tiny.json](discrete_codebooks_linear_probe_tiny.json) | Discrete codec-token linear probe | Learned codebook adapter, temporal mean pooling, and classifier with no sequence blocks |
| [discrete_codebooks_linear_probe_newbob_tiny.json](discrete_codebooks_linear_probe_newbob_tiny.json) | NewBob codec-token linear probe | Full-split validation-driven LR annealing on a block-free classification probe |
| [discrete_codebooks_gated_deltanet_classification_tiny.json](discrete_codebooks_gated_deltanet_classification_tiny.json) | Discrete codec-token classifier | Shared offset codebook embeddings, learned codebook fusion, and a Gated DeltaNet backbone |
| [s4d_sobolev_controls/](s4d_sobolev_controls/) | Matched Sobolev beta controls | Unbounded, bounded, fixed, and lower-LR beta smoke recipes |
| [softcap_plain.json](softcap_plain.json) | Logit softcap | Bounded logits before loss |
| [qk_norm_tiny.json](qk_norm_tiny.json) | QK-norm attention | Learned per-head-dimension Q/K RMSNorm |
| [differential_attention_tiny.json](differential_attention_tiny.json) | Differential attention | DIFF Transformer two-softmax attention variant |
| [layernorm_sandwich_tiny.json](layernorm_sandwich_tiny.json) | LayerNorm sandwich stack | HF-exportable GPT-BERT-style norms and GEGLU |
| [gpt2_strict_small_2026.json](gpt2_strict_small_2026.json) | GPT-2 strict-small baseline | Learned absolute positions, GPT-2 FFN/norm/bias layout, native GPT-2 HF export |
| [mlm_tiny.json](mlm_tiny.json) | Bidirectional transformer | Masked language modeling objective |
| [mlm_wwm_curriculum_tiny.json](mlm_wwm_curriculum_tiny.json) | MLM masking curriculum | Whole-word masking followed by token masking |
| [word_structural_mlm_tiny.json](word_structural_mlm_tiny.json) | MLM + word-structural auxiliary | Local shuffle reconstruction on unmasked spans |
| [hybrid_tiny.json](hybrid_tiny.json) | Hybrid transformer | Causal plus masked-objective training, with per-batch default mixing and optional per-example mixing |
| [block_diffusion_tiny.json](block_diffusion_tiny.json) | Block diffusion | Block-wise masked-diffusion objective (`training.objective: "block_diffusion"`); train, then sample with `-mode generate-diffusion` |
| [hybrid_block_diffusion_tiny.json](hybrid_block_diffusion_tiny.json) | Hybrid block diffusion | Batch-level causal plus block-diffusion schedule |
| [multihead_mntp_diffusion_tiny.json](multihead_mntp_diffusion_tiny.json) | Multihead scorer + denoiser | Shared trunk with an MNTP/BERT-MLM scorer head and native block-diffusion denoiser head |
| [multihead_mntp_rtd_tiny.json](multihead_mntp_rtd_tiny.json) | Multihead scorer + RTD | Shared trunk with an MNTP/BERT-MLM scorer head and ELECTRA-style replaced-token detector |
| [multihead_mntp_rtd_dedicated_tiny.json](multihead_mntp_rtd_dedicated_tiny.json) | Multihead scorer + dedicated RTD | ELECTRA-style detector with a separate small MLM generator |
| [multihead_mntp_energy_tiny.json](multihead_mntp_energy_tiny.json) | Multihead scorer + energy ranking | Shared trunk with an MNTP/BERT-MLM scorer head and native minimal-pair energy head |
| [multihead_mntp_span_pll_ranking_tiny.json](multihead_mntp_span_pll_ranking_tiny.json) | Multihead scorer + span-PLL ranking | Exportable MNTP/BERT-MLM scorer regularized by minimal-pair span PLL |
| [invariance_mlm_tiny.json](invariance_mlm_tiny.json) | Structured masked-LM invariance | MLM with explicit two-view symmetric-KL consistency pairs |
| [pll_margin_mlm_tiny.json](pll_margin_mlm_tiny.json) | Directional masked-span PLL margin | MLM with explicit preferred/contrast annotated target-span pairs |
| [block_diffusion_sampler_sweep.json](block_diffusion_sampler_sweep.json) | Block diffusion sampler variant | Same tiny block-diffusion backbone with more aggressive sampler defaults |
| [distillation_tiny.json](distillation_tiny.json) | Teacher distillation | Causal LM with internal teacher ensemble loss |
| [distillation_mntp_tiny.json](distillation_mntp_tiny.json) | Masked teacher distillation | MNTP/BERT-MLM scorer distilled from masked teacher checkpoints |
| [data2vec_hybrid_tiny.json](data2vec_hybrid_tiny.json) | EMA representation distillation | Hybrid masked training with data2vec auxiliary loss |
| [swa_ema_tiny.json](swa_ema_tiny.json) | SWA/EMA averaging | Final and averaged checkpoint artifacts |
| [deberta_relative_tiny.json](deberta_relative_tiny.json) | Relative attention transformer | DeBERTa P2C/C2P relative position bias |
| [parallel_hybrid_branches_tiny.json](parallel_hybrid_branches_tiny.json) | Parallel attention + HGRN2 | Heterogeneous parallel group with a zero-initialized recurrent branch |
| [lamb_plain_tiny.json](lamb_plain_tiny.json) | LAMB optimizer | Whole-model LAMB optimizer on a tiny transformer |
| [moe_tiny.json](moe_tiny.json) | Sparse MoE transformer | Top-k routed SwiGLU feed-forward experts |
| [mamba3_canonical_2L.json](mamba3_canonical_2L.json) | Canonical Mamba-3 SSM | Paper-aligned recurrent token mixer, no attention |
| [continuous_s4d_classification_tiny.json](continuous_s4d_classification_tiny.json) | S4D-Lin SSM | HiPPO-derived LTI diagonal mixer for continuous sequence classification |
| [retnet_2L.json](retnet_2L.json) | RetNet | Exponential decay retention |
| [rwkv_2L.json](rwkv_2L.json) | RWKV | Linear attention with time decay |
| [hgrn2_2L.json](hgrn2_2L.json) | HGRN2 mixer | Matrix-state recurrence token mixer |
| [ttt_mlp_tiny.json](ttt_mlp_tiny.json) | TTT-MLP mixer | Native nonlinear per-sequence model-state updates |
| [mlstm_2L.json](mlstm_2L.json) | mLSTM mixer | Stabilized matrix-memory token mixer |
| [perceiver_2L.json](perceiver_2L.json) | Perceiver | Latent bottleneck cross-attention |
| [custom_geglu.json](custom_geglu.json) | Custom block | Gated feed-forward block defined in pure JSON |
| [unet_transformer.json](unet_transformer.json) | U-Net transformer | Skip connections, block scales, residual mixing |
| [recurrent_parallel.json](recurrent_parallel.json) | Recurrent parallel | Depth recurrence, parallel residuals, TTT |

## Which config should I use?

- **Config-only ViT initialization**: [vit_pytorch_init.json](vit_pytorch_init.json) demonstrates `pytorch_linear_all` across all 38 affine matrices, with unit-normal positional/CLS embeddings and explicit zero classifier dropout. It is an initialization example, not a benchmark accuracy claim. Match image normalization and augmentation `pad_value` to your prepared data and tune the schedule/batch size for the experiment.

- **Learning mixlab**: Start with `plain_3L.json` — it trains in seconds.
- **Masked objectives**: Use `mlm_tiny.json` as the smallest bidirectional MLM starting point.
- **Nucleotide sequences**: Prepare FASTA with `-input-format fasta`, then use `nucleotide_dna_causal_tiny.json` or `nucleotide_dna_mlm_tiny.json` for record-isolated attention models. For recurrent/SSM causal pretraining, prepare with `-nucleotide-framing stream` and use `nucleotide_dna_mamba3_canonical_stream_tiny.json`. Match `vocab_size` to the emitted `nucleotide_vocab.json` when enabling ambiguity symbols beyond the default `N`.
- **Reverse-complement DNA comparison**: Use the matched `nucleotide_dna_rc_augmented_classification_tiny.json` and `nucleotide_dna_rc_equivariant_classification_tiny.json` configs with labeled FASTA data. The native-only equivariant path shares all backbone weights across orientations and requires mean pooling and zero dropout.
- **Native sequence classification**: Use `sequence_classification_gated_deltanet_tiny.json` with labeled JSONL prepared using `-label-field` or FASTA prepared using `-label-file`. Use `sequence_classification_bidirectional_mamba3_tiny.json` when every recurrent layer should use both sides of the valid sequence; this path is native-only in v1. Warm-start from the matching LM architecture with `-safetensors-load`; Mixlab appends a fresh classifier and fine-tunes the full native backbone.
- **Continuous sequence classification**: Use `continuous_mamba3_classification_tiny.json` for a selective recurrent baseline or `continuous_s4d_classification_tiny.json` for an LTI FFT-convolution baseline with `[N,T,F]` arrays prepared using `-input-format continuous`. Match `input_adapter.feature_dim`, `seq_len`, and `training.classification.num_labels` to the generated manifest. When record lengths are skewed, `continuous_s4d_length_bucketed_classification_tiny.json` adds `training.length_buckets` so each batch runs at the smallest width that fits it; prepare those shards with `-length-file` (or an `.npz` `lengths` array) so the valid lengths reach the loader. See [Length-bucketed classification](../docs/config-training.md#length-bucketed-classification).
- **Discrete codec-token classification**: Use `discrete_codebooks_linear_probe_tiny.json` for an adapter-plus-pooling probe, or `discrete_codebooks_gated_deltanet_classification_tiny.json` for a sequence-mixer model. Both consume integer `[N,T,Q]` arrays prepared using `-input-format codebooks` and explicitly select `weight_init: "pytorch_linear"` for PyTorch classifier parity. Match `num_codebooks`, `codebook_vocab_size`, `seq_len`, and label count to the generated manifest. This path is native-only in v1.
- **Metric-driven classification LR**: Use `discrete_codebooks_linear_probe_newbob_tiny.json` when a reference recipe anneals from full-split validation loss or error rate. Set `val_every_steps` to the reference validation boundary and keep `val_examples: 0` for the full finite split.
- **Whole-word MLM**: Use `mlm_wwm_curriculum_tiny.json` with shards prepared using `-wwm-compatible-tokenizer`. Mixlab derives word starts from the shard-adjacent `tokenizer.json` and changes only host-side mask selection.
- **Word-structural auxiliary**: Use `word_structural_mlm_tiny.json` when you want MLM training with local shuffled-span reconstruction through the same vocab head.
- **Hybrid objectives**: Use `hybrid_tiny.json` for GPT-BERT-style causal plus masked-objective training. Set `training.hybrid_mix_granularity: "example"` when you want mixed causal and masked sequences in the same batch.
- **Block diffusion**: Use `block_diffusion_tiny.json` for the v1 block-wise masked-diffusion objective. Use `hybrid_block_diffusion_tiny.json` to mix causal and block-diffusion batches, and `block_diffusion_sampler_sweep.json` for a sampler-settings variant. Train them like any other config, then sample with `-mode generate-diffusion`. Compare diffusion runs against causal and MLM baselines on the same backbone, using causal validation loss for apples-to-apples model comparison.
- **Dual-head scoring/denoising**: Use `multihead_mntp_diffusion_tiny.json` when you want one shared trunk trained with a masked scorer head plus a native block-diffusion denoiser head. `export-hf` exports the scorer head only; `generate-diffusion` and `score-diffusion` use the configured denoiser head.
- **RTD auxiliary training**: Use `multihead_mntp_rtd_tiny.json` for tied-generator ELECTRA-style training, or `multihead_mntp_rtd_dedicated_tiny.json` when you want a separate small MLM generator. `export-hf` exports the scorer head only; `score-electra` reads native detector scores.
- **Minimal-pair ranking**: Use `multihead_mntp_energy_tiny.json` when you want a native energy head to rank clean sequences below corrupted variants. Use `multihead_mntp_span_pll_ranking_tiny.json` when you want the exportable MLM/MNTP scorer itself regularized by span-masked pseudo-log-likelihood ranking. Set `energy_aggregation: "differing_span"` for local-edit pair data with explicit or derived edit spans. `score-ebm` reads native energies or scorer span-PLL scores depending on `training.minimal_pair.score_source`.
- **Directional paired span PLL**: Use `pll_margin_mlm_tiny.json` when an explicit pair artifact identifies an unchanged target span that should be more predictable in a preferred context than a contrast context. Compile the artifact with `-mode prepare-pairs`; the optional `scripts/make_distractor_margin_pairs.py` produces conservative corpus-only agreement-attractor pairs.
- **Internal distillation**: Use `distillation_tiny.json` for causal teacher distillation, or `distillation_mntp_tiny.json` for masked MNTP distillation. Teacher checkpoints must match `vocab_size`, `seq_len`, and masked configs must also match `mlm_mask_token_id` and tokenizer artifacts when present.
- **EMA representation distillation**: Use `data2vec_hybrid_tiny.json` for experimental online data2vec-style hidden-state targets on masked objective steps. The current implementation prioritizes correctness and uses CPU EMA weight refreshes.
- **Averaged checkpoints**: Use `swa_ema_tiny.json` to keep both live final and SWA/EMA averaged weights.
- **Relative attention**: Use `deberta_relative_tiny.json` for DeBERTa-style P2C/C2P position bias. Add `relative_attention_parameterization: "shared_qk_reuse"` when you want GPT-BERT-style shared relative embeddings instead of per-block position projection weights.
- **Differential attention**: Use `differential_attention_tiny.json` when you want to experiment with DIFF Transformer-style attention noise cancellation. Compare against both a same-seed ordinary-head baseline and a half-head baseline before attributing gains to the subtraction itself.
- **Parallel hybrid branches**: Use `parallel_hybrid_branches_tiny.json` when you want bidirectional attention and a recurrent side branch to read the same input and add their outputs together. The recurrent branch starts zero-gated with `residual_scale_init: 0.0`.
- **Nonlinear test-time-training layer**: Use `ttt_mlp_tiny.json` to exercise the causal TTT-MLP token mixer. Training resets its inner MLP per sequence; eligible native generation and Hugging Face stacks retain request-owned MLP, partial-gradient, and Q/K convolution state across prefill/decode.
- **GPT-2-compatible baseline**: Use `gpt2_strict_small_2026.json` when you need a strict GPT-2-style architecture and native `GPT2LMHeadModel` export instead of Mixlab custom-code export.
- **Character/byte features**: Use `char_features_plain.json` with data prepared using `-char-vocab-size 257`.
- **Packed document boundaries**: Use `packed_segment_mask_tiny.json` when your packed shards already contain a boundary token and you want block-diagonal attention inside each packed sequence.
- **Large-batch optimizer**: Use `lamb_plain_tiny.json` as a minimal whole-model LAMB starting point.
- **Sparse feed-forward experts**: Use `moe_tiny.json` for top-k routed MoE blocks with load balancing.
- **Exploring block types**: Try `mamba3_canonical_2L.json`, `retnet_2L.json`, `rwkv_2L.json`, `hgrn2_2L.json`, `ttt_mlp_tiny.json`, or `mlstm_2L.json`.
- **Custom architectures**: See `custom_geglu.json` and [custom_geglu.md](custom_geglu.md).
- **Advanced features**: `unet_transformer.json` and `recurrent_parallel.json` cover U-Net skips, recurrence, parallel residuals, block scales, residual mixing, tied embeddings, and TTT.

## Companion documentation

- [Feature matrix](../docs/feature-matrix.md) — training, runtime, and export compatibility
- [plain_3L.md](plain_3L.md) — Plain transformer field reference
- [custom_geglu.md](custom_geglu.md) — Custom block JSON format reference
