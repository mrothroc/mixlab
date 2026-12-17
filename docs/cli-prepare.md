# CLI: Data Preparation

For image patch arrays, optional `-config model.json` supplies a
`linear_patches` adapter geometry contract to `-input-format continuous`.
Preparation checks `[T,F]` and full-image lengths before writing shards; it
does not apply training augmentation. See [Image patches](image-patches.md).

`prepare` converts text, FASTA, continuous feature arrays, or discrete
multi-codebook arrays into binary shards
that Mixlab can train and evaluate against. See [data.md](data.md) for examples
and representation compatibility notes.

The installed `mixlab` binary contains the preparation scripts; a Mixlab source
checkout and `MIXLAB_SCRIPTS` are not required. The scripts run through
Python **3.10 or newer** via `python3` from `PATH`. An older system interpreter
(such as Python 3.9 on some Macs) must be replaced on `PATH` with a supported one.
Text preparation requires `numpy` and `tokenizers`;
FASTA, continuous-array, codebook-array, and grid preparation require `numpy`.

`-input-format grid` accepts a JSON manifest of aligned NCHW `.npy` arrays
and explicit splits. [Paired grids](paired-grids.md) also accept explicitly
declared NHWC arrays. Optional `-config` validates the grid geometry. See
[Dense grid regression](dense-grid.md) for the complete manifest contract.

```bash
python3 -m pip install numpy tokenizers
```

From a source checkout, `requirements-prepare.txt` pins the versions CI installs
for the preparation tests:

```bash
python3 -m pip install -r requirements-prepare.txt
```

Set `MIXLAB_SCRIPTS=/path/to/scripts` only when intentionally testing modified
development copies of `prepare.py` and `prepare_records.py`.

The CLI and RunPod Docker images include these preparation dependencies. See
[Docker preparation](../docker/README.md#preparing-data-inside-docker).

By default, `prepare` reserves **10%** for validation (`-val-split 0.1`). Pass
`-val-split 0` when preparing an already-separated training or evaluation split
and you need to retain all its data.

```bash
./mixlab -mode prepare \
  -input data/raw/corpus.jsonl \
  -prepare-output-dir data/example \
  -vocab-size 16384 \
  -text-field text
```

| Flag | Description |
|------|-------------|
| `-input` | Required. Input text/JSONL/FASTA path, directory, or continuous/codebook `.npy`/`.npz` array. |
| `-input-format` | Input representation: `text` (default), `fasta`, `continuous`, or `codebooks`. |
| `-prepare-output-dir` | Output directory for shards and tokenizer artifacts. Preferred alias for legacy `-output`. |
| `-output` | Legacy output directory. |
| `-vocab-size` | BPE vocabulary size when training a tokenizer. Default: `1024`. |
| `-val-split` | Fraction of tokens reserved for validation, or fraction of records with `-frame-per-record`. Default: `0.1`. |
| `-tokenizer-path` | Existing `tokenizer.json` to reuse instead of training a tokenizer. |
| `-wwm-compatible-tokenizer` | Train or validate tokenizer metadata suitable for whole-word MLM. The built-in path uses prefix-space ByteLevel BPE and reserves `[PAD]`, `[CLS]`, `[SEP]`, `[UNK]`, and `[MASK]` as ids `0..4`. |
| `-text-field` | JSONL field that contains text. Default: `text`. |
| `-label-field` | JSONL integer-label field. Enables labeled one-record-per-row classification shards. |
| `-label-file` | Label TSV: FASTA `id<TAB>label` or continuous/codebook `row_index<TAB>label`. |
| `-continuous-modality` | Lowercase manifest modality identifier for continuous arrays. Default: `continuous`. |
| `-codebook-vocab-size` | Required for codebook arrays. Exclusive upper bound for every code ID. |
| `-codebook-modality` | Lowercase manifest modality identifier for codebook arrays. Default: `audio`. |
| `-length-file` | Optional codebook `row_index<TAB>valid_length` TSV. |
| `-frame-per-record` | Preserve each input text/JSONL record and train it as one independently framed row. |
| `-record-seq-len` | Required with `-frame-per-record`. Fixed row length including BOS/EOS and PAD. |
| `-record-pad-id` | Required PAD token ID for per-record rows. |
| `-record-bos-id` | Required BOS token ID for per-record rows. |
| `-record-eos-id` | Required EOS token ID for per-record rows. |
| `-record-overflow` | Policy when a tokenized record exceeds `record-seq-len - 2`: `error` (default), `drop`, or `truncate`. |
| `-char-vocab-size` | Write tokenizer-level `char_features.bin` with this char vocab size. `0` disables. |
| `-char-max-per-token` | Fixed char feature slots per token when char features are enabled. Default: `16`. |
| `-minimal-pair-out` | Optional JSONL path for corpus-derived clean/corrupt minimal-pair records. |
| `-minimal-pair-corruptions` | Comma-separated corruption families. Default: `agreement,attractor,word_order`. |
| `-minimal-pair-weights` | Optional family weights as JSON (`{"agreement":1}`) or comma-separated `family=value` entries. Missing enabled families default to `1`. |
| `-minimal-pair-morphology` | Morphology source for generated pairs. V1 supports `induced`, using corpus-token frequency tables plus built-in broad alternations. |
| `-minimal-pair-max-pairs` | Maximum generated minimal pairs. `0` lets `prepare` choose from input size. |
| `-minimal-pair-seed` | Deterministic seed for minimal-pair generation. Default: `1234`. |
| `-minimal-pair-report-out` | Optional JSON report with accepted/rejected counts, rejection reasons, weights, attempts, and seed. |
| `-minimal-pair-sample-out` | Optional audit JSONL containing clean/corrupt text and token IDs for a bounded sample of accepted pairs. |
| `-minimal-pair-sample-count` | Maximum audit samples to write. Default: `20`. |
| `-nucleotide-alphabet` | FASTA alphabet: `dna` (default) or `rna`. |
| `-nucleotide-ambiguous-symbols` | Comma-separated IUPAC ambiguity symbols to include. Default: `N`; complementary partners are added automatically. |
| `-nucleotide-invalid-symbol-policy` | FASTA invalid-symbol handling: `error` (default), `map_to_n`, or `skip`. `map_to_n` requires `N` in the vocabulary. |
| `-nucleotide-framing` | FASTA shard layout: `record` (default) or `stream`. |
| `-nucleotide-stream-separator` | Separator inserted between contigs in stream mode: `eos` (default) or `none`. |

## FASTA nucleotide data

FASTA preparation uses a fixed base-level vocabulary instead of training a
text tokenizer:

```bash
./mixlab -mode prepare \
  -input reference.fasta \
  -input-format fasta \
  -prepare-output-dir data/reference-dna \
  -nucleotide-alphabet dna \
  -nucleotide-ambiguous-symbols N,R,Y
```

The first IDs are always `<PAD>=0`, `<BOS>=1`, `<EOS>=2`, and `<MASK>=3`,
followed by `A,C,G,T` for DNA or `A,C,G,U` for RNA and then enabled ambiguity
symbols in canonical IUPAC order. Preparation writes `nucleotide_vocab.json`
and, by default, record-oriented `mixlab_sequence_shard_v1` shards. Contigs
remain separate records; the runtime packs framed contig chunks into fixed rows
and supplies block-diagonal segment IDs and loss masks automatically. Do not
also set `training.attention_segment_mask` for these datasets.

For recurrent or SSM causal pretraining, emit a continuous token stream instead:

```bash
./mixlab -mode prepare \
  -input reference.fasta \
  -input-format fasta \
  -prepare-output-dir data/reference-dna-stream \
  -nucleotide-framing stream \
  -nucleotide-stream-separator eos
```

Stream mode splits train and validation data by contig first, then concatenates
each split and writes `mixlab_token_shard_v1` with
`sequence_layout: "continuous_stream"`. It never enables attention segment
masking. Train it with causal `training.example_framing`, where
`content_len = seq_len - 2`, `bos_id = 1`, and `eos_id = 2`. The default EOS
separator marks source-contig transitions without resetting recurrent state;
`none` allows direct cross-contig transitions. Reverse-complement augmentation
operates independently on biological runs inside each framed row while leaving
special tokens fixed. Labeled FASTA classification remains record-only.

Text tokenizer, whole-word, char-feature, and minimal-pair preparation flags
are rejected with `-input-format fasta` rather than being silently ignored.

## Continuous feature arrays

Use `continuous` input for already-decoded numeric sequences. The source is a
NumPy `.npy` array shaped `[N,T,F]` or an `.npz` archive with a `features`
array. A label file must cover every row index exactly once:

```bash
./mixlab -mode prepare \
  -input data/features.npy \
  -input-format continuous \
  -label-file data/labels.tsv \
  -continuous-modality waveform \
  -val-split 0.1 \
  -prepare-output-dir data/waveform
```

This path writes atomic float32 frame-plus-label shards and a continuous
dataset manifest. It does not train or require a tokenizer. The manifest
records `T`, `F`, dtype, modality, label count, and split class counts; all
shape/task fields are checked against the model before trainer construction.
See [Continuous sequence input](continuous-input.md).

## Discrete codebook arrays

Use `codebooks` for frozen codec/RVQ outputs shaped `[N,T,Q]`. A `.npz` must
contain `codebook_tokens` and may contain integer `lengths: [N]`. Labels must
cover every row exactly once.

```bash
./mixlab -mode prepare \
  -input data/codec_tokens.npy \
  -input-format codebooks \
  -codebook-vocab-size 1024 \
  -label-file data/labels.tsv \
  -length-file data/lengths.tsv \
  -prepare-output-dir data/audio_codes
```

Preparation rejects non-integer arrays and every ID outside the declared
codebook vocabulary. It writes atomic int32 code-plus-label-plus-length shards;
no tokenizer is used. See [Discrete codebook input](discrete-codebooks-input.md).

## Per-record causal examples

Use per-record framing when every source record is a complete generative
example, such as a molecule string, sentence, code snippet, or biological
sequence:

```bash
./mixlab -mode prepare \
  -input examples.jsonl \
  -text-field text \
  -tokenizer-path tokenizer.json \
  -prepare-output-dir data/examples \
  -frame-per-record \
  -record-seq-len 64 \
  -record-pad-id 0 \
  -record-bos-id 1 \
  -record-eos-id 2 \
  -record-overflow drop
```

Preparation writes variable-length records without BOS, EOS, or padding. At
load time, each record becomes `[BOS] content [EOS] [PAD]...`; causal loss is
active through the EOS target and zero for every PAD target. Records are
shuffled as units and never share or cross a row. Tokenizer-added special
tokens are disabled while encoding records so framing tokens are not doubled.

The manifest records `sequence_layout: "one_record_per_row"`, the required
`record_seq_len`, semantic token IDs, and per-split record counts, dropped and
truncated counts, and mean/max tokenized lengths. V1 supports causal training
for unlabeled records. Prefer `error` or `drop` when record completeness
matters; `truncate` is an explicit lossy policy.

## Labeled sequence classification

For JSONL, set `-label-field` alongside the text and framing fields:

```bash
./mixlab -mode prepare \
  -input data/classification.jsonl \
  -prepare-output-dir data/classification \
  -text-field sequence \
  -label-field label \
  -record-seq-len 514 \
  -record-pad-id 0 -record-bos-id 1 -record-eos-id 2 \
  -record-overflow error
```

Each record must contain an integer label. Labels must form a contiguous set
`0..num_labels-1` with at least two classes. The validation split is
deterministic and class-aware, preserving at least one training example for
each class. Preparation preserves source record order within the train and
validation splits; class-aware splitting does not globally shuffle records.
Shuffle class-ordered inputs and their labels together before preparation so
individual shards and batches are not class-pure.

For FASTA, provide a sibling label TSV:

```bash
./mixlab -mode prepare \
  -input data/sequences.fasta \
  -input-format fasta \
  -label-file data/labels.tsv \
  -prepare-output-dir data/classification \
  -nucleotide-alphabet dna \
  -record-seq-len 502 \
  -record-overflow error
```

The TSV IDs must match the FASTA record IDs exactly. Labeled preparation writes
`mixlab_labeled_sequence_shard_v1`, where labels are stored atomically with
record offsets and tokens, plus manifest task metadata and per-split class
counts. This prevents token and label shuffles from drifting apart.

When `-char-vocab-size` is enabled, `prepare` writes a reusable
tokenizer-level `char_features.bin` next to `tokenizer.json`. Configs with
`char_vocab_size > 0` expect that artifact during training, eval, and
generation.

When `-tokenizer-path` is used, prepare writes an exact copy of the supplied
`tokenizer.json` next to the generated shards. Add
`-wwm-compatible-tokenizer` to validate that it exposes a supported word-start
convention. Native SentencePiece `.model` files must first be converted to a
Hugging Face fast `tokenizer.json`.

Every successful text preparation also writes `mixlab.dataset.json`. The
manifest declares the discrete-token representation, text modality, actual
tokenizer vocabulary size, special tokens, tokenizer artifact, and exact split
token/shard counts. It is additive: older shard directories without a manifest
remain readable. See [data.md](data.md#dataset-manifest) for the schema.

When `-minimal-pair-out` is set, `prepare` writes JSONL records shaped as
`{"id":"...","clean":[...],"corrupt":[...],"family":"..."}`. The generator
uses only the input corpus text and tokenizer, applies broad stochastic
corruptions, applies deterministic per-family sampling weights, filters
duplicates, and reports accepted/rejected counts by family. The available
families are `agreement`, `attractor`, `word_order`, `npi_licensor`,
`quantifier_scope`, and `filler_gap`. Use `-minimal-pair-report-out` for a
machine-readable balance/rejection report and `-minimal-pair-sample-out` for
human inspection before training. Use the generated JSONL from
`training.minimal_pair.path` with a native energy head or scorer span-PLL
minimal-pair regularizer.

## `prepare-pairs`

`prepare-pairs` validates explicit minimal-pair, structured invariance-pair,
or annotated PLL-margin JSONL files, then can compile them to compact binary
shards for faster startup. It does not tokenize raw text; records must already
contain token IDs.

```bash
./mixlab -mode prepare-pairs \
  -config examples/multihead_mntp_energy_tiny.json \
  -pair-in data/pairs.train.jsonl \
  -pair-out data/pairs.train.mpair
```

You can omit `-pair-out` to run validation only. With `-config`, Mixlab uses
the config's `vocab_size` and `seq_len` as validation limits; if `-pair-in` is
omitted and the config has a JSONL `training.minimal_pair`,
`training.invariance`, or `training.pll_margin` source, Mixlab uses that path.
Without `-config`, pass
`-vocab-size`; use `-pair-max-len` to enforce a maximum view length.

| Flag | Description |
|------|-------------|
| `-pair-in` | Minimal-pair, invariance-pair, or PLL-margin JSONL input. Required unless `-config` supplies a JSONL pair path. |
| `-pair-out` | Optional compiled binary output. Omit for validation-only runs. |
| `-config` | Optional config used to infer `vocab_size`, `seq_len`, and pair input path. |
| `-vocab-size` | Token-id upper bound when no config is supplied. |
| `-pair-max-len` | Maximum pair-view length. `0` uses config `seq_len` when a config is supplied; otherwise no length cap. |

Compiled shards are used with:

```jsonc
"training": {
  "minimal_pair": {
    "source": "bin",
    "path": "data/pairs.train.mpair"
  }
}
```

Invariance records use `view_a`, `view_a_pos`, `view_b`, and `view_b_pos`.
Both positions are required and must point to the same token ID, which Mixlab
masks before comparing their vocabulary distributions. A compiled invariance
artifact can be referenced with `training.invariance.source: "file"` (automatic
format detection) or `"bin"`.

PLL-margin records use `view_pos`, `target_pos_positions`, `view_neg`,
`target_neg_positions`, and `target_ids`. Both position lists are non-empty,
strictly increasing, and must select the same token-id span supplied in
`target_ids`. Mixlab masks the complete annotated span in both views, ranks its
log pseudo-likelihood higher in `view_pos`, and anchors its prediction in that
preferred view. `training.pll_margin.source: "file"` auto-detects JSONL or its
compiled binary artifact. The target is general-purpose; the optional
`scripts/make_distractor_margin_pairs.py` tool is one conservative corpus-only
producer for agreement-attractor experiments.

When `energy_aggregation` is `"differing_span"`, pair JSONL may include
`clean_span` and `corrupt_span` half-open ranges. If spans are omitted, Mixlab
derives them by token alignment while validating or loading the pair data.
