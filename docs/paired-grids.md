# Paired grids and binary response maps

Use this native grid task when each example is two aligned images and the
desired output is a map of binary logits. Each image has a fixed shape, but
the two shapes and the response size may differ. For continuous regression,
bit masks or vectors, use the [single-grid workflow](dense-grid.md).

## Run the tiny example

From the checkout, use a Mixlab binary built with MLX for training and
prediction. The data generator and prepare step need Python 3 with NumPy,
not PyTorch. Use new output directories.

```bash
cfg=examples/grid_paired_tiny.json
python3 examples/grid_paired_data.py pairs-source
mixlab -mode validate -config "$cfg"
mixlab -mode count -config "$cfg"
mixlab -mode optimizer-report -config "$cfg"
mixlab -mode inspect-contract -config "$cfg"

mixlab -mode prepare -input-format grid -config "$cfg" \
  -input pairs-source/fit.json -prepare-output-dir fit
mixlab -mode prepare -input-format grid -config "$cfg" \
  -input pairs-source/predict.json -prepare-output-dir predict

mixlab -mode arch -config "$cfg" -train fit/mixlab.dataset.json \
  -checkpoint-dir run -checkpoint-every 2 -val-every 6 \
  -safetensors final.safetensors
mixlab -mode eval -config "$cfg" -train fit/mixlab.dataset.json \
  -safetensors-load final.safetensors
mixlab -mode predict-grid -config "$cfg" -grid-in predict/mixlab.dataset.json \
  -safetensors-load final.safetensors -grid-out maps

# Optional replay from just before the first partial batch
mixlab -mode arch -config "$cfg" -train fit/mixlab.dataset.json \
  -resume run/step_000002.resume.json -val-every 6 -safetensors resumed.safetensors
```

The [example graph](../examples/grid_paired_tiny.json) crops the center of
a 4x5 image, concatenates a 2x3 image along the channel axis, and learns a
1x1 convolution with two coefficients. The [generator](../examples/grid_paired_data.py)
sets the label to 1 where the two values sum to more than zero. Five pixels
per pair have weight 0.2; the sixth is ignored. With zero initial logits,
the initial loss is approximately 0.6931. Inspect `maps/predictions.json`
and the three float32 `[1,2,3]` arrays. Relative to row 0, row 1 changes
only the first image at one pixel and row 2 only the second at another.

## Model contract

Specify both `input_adapter.paired_grid` and `dense_regression.loss`:

```json
{
  "input_adapter": {
    "kind": "grid", "channels": 1, "height": 4, "width": 5,
    "paired_grid": {"channels": 1, "height": 2, "width": 3}
  },
  "dense_regression": {
    "output": "net.logits", "target_channels": 1, "loss": "weighted_bce_logits"
  }
}
```

Use one named custom graph, `training.objective: "dense_regression"` and
`training.batch_size` in pairs. Graph aliases `x` and `z` bind to NHWC
`grid` and `grid_paired` respectively. Both must reach the selected
`[B,Hout,Wout,1]` activation. Its shape determines the label and prediction
geometry. Weight symbols `C`, `IH`, `IW` still refer to `x`. Share weights by
referring to the same declaration. Batch-axis slices or permutations are
not supported. Use declared kernels with `conv2d` and the dedicated
[`xcorr2d` matcher](#template-matching) for dynamic templates. Supply already
aligned images: no vector inputs, D4, normalization metadata or `metric_scale`.
Use native checkpoints. Loading checks both input shapes, response shape
and loss as well as the usual weight inventory. No HF or Torch state export.

## Template matching

To locate a small pattern inside a larger image, use the same walkthrough
in a fresh directory, replacing the first two commands with:

```bash
cfg=examples/grid_matching_tiny.json
python3 examples/grid_matching_data.py pairs-source
```

The [tiny matcher](../examples/grid_matching_tiny.json) shares a padded
3x3 encoder across a 5x6 template and an 11x14 search image. The
[NumPy fixture](../examples/grid_matching_data.py) puts half the total
loss weight on the true offset and half on the other 62 offsets combined.
Each prediction is a raw `[1,7,9]` map. Look for the maximum in the first
channel. The five expected zero-based (row, column) peaks are (1,5),
(0,0), (1,5), (6,8) and (4,3). These are top-left offsets, not centers.

```json
{"op":"xcorr2d","inputs":["zrelu1","xrelu1"],"output":"response"}
```

Pass the **template first**: an NHWC feature from `z` of shape
`[B,h,w,C]`, then a search feature from `x` of shape `[B,H,W,C]`.
Both must come from separate branches before merging. Each output is
the sum of products between one template and the matching search window
in the same record, over all pixels and channels. No reversal, padding,
learned kernel or extra parameters. The template must fit. Stride is one
feature cell and the FP32 response has shape `[B,H-h+1,W-w+1,1]`.
Both inputs receive gradients. To normalize the response, use its own
one-channel `spatial_batch_norm` after the match.

The [five-convolution example](../examples/grid_matching_conv5.json)
requires its own RGB pairs: 127x127 templates, 255x255 search images
and 33x33 supervision. Its linear final features are 17x17 and 49x49
with 32 channels. One response cell advances four input pixels. This
example demonstrates the graph, not image cropping or a tracking loop.

### Candidate embeddings

After training the **tiny matcher** above, capture the shared encoder's two
outputs and the raw correlation map alongside the normal predictions:

```bash
mixlab -mode predict-grid -config examples/grid_matching_tiny.json \
  -safetensors-load final.safetensors -grid-in predict/mixlab.dataset.json \
  -grid-features net.zrelu1,net.xrelu1,net.response -grid-out readout
```

Each candidate is a template-sized window in the search feature map.
Flatten both in the same order. Their dot product recovers the raw response,
not the logit after the final normalization:

```python
import json
from pathlib import Path
import numpy as np

root = Path("readout")
record = json.loads((root / "predictions.json").read_text())["records"][0]
features = json.loads((root / "features.json").read_text())["features"]
maps = {f["name"]: np.load(root / f["directory"] / record["file"]) for f in features}
z, x = maps["net.zrelu1"], maps["net.xrelu1"]
_, h, w = z.shape
row, col = 1, 5
candidate = x[:, row:row+h, col:col+w].ravel()
score = z.ravel().astype(np.float64) @ candidate
np.testing.assert_allclose(score, maps["net.response"][0, row, col], rtol=2e-5, atol=2e-5)
```

For the five-convolution example select `net.zconv5,net.xconv5,net.response`
with its own checkpoint and paired input. Window coordinates refer to
feature cells. Choosing candidates, comparing embeddings over time and
maintaining any per-sequence state are up to the caller. See the
[readout format](dense-grid.md#frozen-feature-maps).

## Coupled SGD

The [recipe generator](../examples/grid_matching_recipe.py) keeps the
matching graph intact and sets explicit initialization and training options.
For a 25-update smoke run use the template-matching walkthrough above,
replacing the config assignment with:

```bash
python3 examples/grid_matching_recipe.py --tiny > tiny.json
cfg=tiny.json
```

For full-size RGB pairs, prepare with the five-convolution example first,
then size the update budget from the actual train split:

```bash
python3 examples/grid_matching_recipe.py --manifest fit/mixlab.dataset.json \
  --epochs 55 --batch-size 8 > matching.json
mixlab -mode optimizer-report -config matching.json
mixlab -mode arch -config matching.json -train fit/mixlab.dataset.json \
  -checkpoint-dir run -checkpoint-every 500 -safetensors final.safetensors
```

Size and label the pairs yourself. For balanced binary supervision with
both classes present, assign half the mass per pair to each class, divided
equally among that class's pixels. A full supervised pair takes 982,560
bytes plus indexing: 100,000 pairs need about 98 GB of shards. Replaying
that set for 55 epochs does **not** produce 55 different crop sets. Storing
all those views independently would need about 5.4 TB plus source arrays.
For fresh crops without materializing each epoch, use the
[generated training source](generated-grids.md) with a fixed validation split.

The recipe initializes OHWI kernels from a zero-mean normal distribution
with standard deviation `sqrt(2/(Kh*Kw*Cout))`, using the full output
width even for grouped convolutions. Convolution biases start at zero.
The following training options are independent of the graph's weight names:

```json
{
  "optimizer": "sgd_coupled", "lr": 0.01, "weight_decay": 0.0005,
  "grad_clip": 0,
  "grid_sgd": {
    "momentum": 0.9, "conv_bias_lr_multiplier": 2,
    "norm_scale_lr_multiplier": 2
  },
  "grid_epoch_decay": {"epochs": 50, "final_lr": 0.0001}
}
```

For each distinct trainable tensor, accumulate `v = momentum*v + g + decay*w`
from zero and apply `w -= lr*multiplier*v`. The gradient includes both
uses of shared weights. Only convolution kernels decay. Kernels and spatial
BatchNorm offsets use the base LR. Biases and norm scales (including the
response scale) use their respective multipliers. Tied roles must agree.
Use no clipping, per-group overrides or Nesterov. Running statistics are
buffers, never optimized.

The optional epoch schedule also works with other supported paired-grid
optimizers. It holds one rate for every consumed batch in an epoch,
including the short last batch. This example decays geometrically from
0.01 at epoch 1 to 0.0001 at epoch 50, then holds even if training is
extended. Omit phases, warmup, hold, warmdown, LR schedule steps and
minimum LR fraction. The generator sets `steps` to the requested passes
times the rounded-up train batches per pass. Resume restores the sampler,
schedule, momentum and running statistics; loading only weights does not.
The grid log numbers epochs from zero, so the first epoch appears as
`epoch=0`. In a fresh deep model, saved sigmas start at zero and build
up gradually. Early validation logits and BCE can be very large even
with finite training loss. Allow the running statistics to settle before
comparing models or using early stopping.

### Measure matching throughput

Run in a new process with an MLX build environment. This command measures
the full graph on synthetic pairs without files or a PyTorch dependency:

```bash
python3 examples/grid_matching_recipe.py --batch-size 8 > bench.json
MLX_ENABLE_TF32=0 MIXLAB_GRID_BENCH_CONFIG="$PWD/bench.json" \
  MIXLAB_GRID_BENCH_STEPS=25 go test -tags mlx ./train \
  -run '^TestGridTrainingBenchmark$' -count=1 -v -timeout 10m
```

Record the device and config hash from `GRID_BENCHMARK`. The first step
includes initial compilation. The rate excludes the first five updates,
then times submission through synchronized loss collection, including
backpropagation and the optimizer. MLX peak memory includes startup and
warmup but not host batch storage. For end-to-end rates use the training
command on prepared shards and compare [loader and wall metrics](dense-grid.md#loader-and-throughput);
include validation and checkpoint cadence when reporting results.

## Shared encoders

To train a shared encoder on the same data, set
`cfg=examples/grid_paired_encoder_tiny.json` in the walkthrough and use a
fresh checkpoint directory. The [encoder example](../examples/grid_paired_encoder_tiny.json)
applies one learned convolution to both images, normalizes each branch, adds
aligned features and projects them to logits. The two convolutions refer to
the same kernel and bias. Both contribute gradients, but each parameter is
stored and optimized once. For grouped kernels and overlapping pooling see
the [grid operator table](dense-grid.md).

Declare four channel vectors of shape `[C]` and use them in this order:

```json
{"op":"spatial_batch_norm","inputs":["ax","gamma","beta","mean","sigma"],
 "output":"nx","params":{"rate":0.05}}
```

- Gamma starts at one; beta, running mean and running sigma start at zero.
  Omit explicit initializers. Reuse all four names with the same rate on
  the other branch. A single use, including after merging branches, is also
  valid. Use separate vectors for independent layers.
- Training computes each branch's channel mean and sigma
  (`sqrt(population variance + 1e-5)`) over real records and spatial positions.
  Padding is excluded; a real pair with zero loss weights still participates.
  Gradients flow through these batch statistics.
- After a successful update each buffer becomes
  `(1-rate)*old + rate*observation`, with `0 < rate <= 1` (default 0.05).
  Shared layers average the two observations equally, regardless of image area.
  Buffers are checkpointed, not optimizer parameters.
- Validation and prediction use the saved mean and sigma directly. Fresh
  training waits for the first committed observation before validation.
  Prediction rejects a missing or nonpositive sigma. Resume restores the
  running values; loading checks their logical roles as well as their shapes.
  These semantics are separate from classification BatchNorm.

## Data and storage

Paths are relative to the source JSON. All splits share one geometry and
one layout, default `NCHW`. To use channel-last NumPy arrays specify
`"layout":"NHWC"` for **all** four arrays. Example supervised source:

```json
{
  "layout": "NHWC",
  "records_per_shard": 64,
  "splits": {
    "train": {
      "inputs": "x.npy", "paired_inputs": "z.npy",
      "targets": "labels.npy", "loss_weights": "weights.npy"
    }
  }
}
```

Row order defines correspondence. Each split may also reference `ids` and
`groups` JSON arrays as in [grid prepare](dense-grid.md#prepare). One ID
covers the whole pair, including labels and weights. Use a **separate**
source for label-free prediction, e.g.
`{"splits":{"predict":{"inputs":"x.npy","paired_inputs":"z.npy"}}}` for NCHW.

- Images and binary targets: finite float16 or float32, stored as float32.
- `train` and `val` require both targets and float32 `loss_weights`, with
  identical one-channel response shapes. Weights must be finite and
  nonnegative. To ignore a pixel use weight zero and a valid label (0 or 1).
  There is no packed `masks` input in this mode.
- Prepare reads memory-mapped arrays and writes one shard at a time.
  Budget `4 * (Cx*Hx*Wx + Cz*Hz*Wz + 2*Hout*Wout)` bytes per pair plus
  1,024 header bytes and ID JSON per shard. Drop the response term for
  prediction. For example, RGB 255x255 and 127x127 inputs with a 17x17
  response use 976,160 bytes per supervised pair. Budget separately for
  source arrays. Try a small split first and inspect the loader's decoded
  pool and scratch estimates before increasing batch size or prefetch.
- This is a finite dataset, shuffled and reused each epoch. Mixlab does
  not resample new crops. Generate any additional pairs externally before
  preparation. Do not overwrite shards in a run; resume checks data identity.

The little-endian `mixlab_grid_shard_v4` header is 256 uint32 words:
`20261217, 4, 1, Cx, Hx, Wx, Ct, count, id_json_bytes, 0, 0, Cz, Hz, Wz, Hout, Wout`,
then zeros. After the UTF-8 ID array each record stores contiguous float32
CHW planes: x, z, targets, weights. Without supervision Ct, Hout and Wout
are zero and both response arrays are absent.

## Reduction and prediction

For each logit s, label y and weight w, sum `w * softplus((1-2*y)*s)`
over all pixels and divide by the number of real pairs. Weights are not
binarized or renormalized. A zero-weight map still counts as a real pair;
padding does not. A training batch with no positive weights fails before
an optimizer update. Evaluation pools the full validation split and rejects
a split with no positive weights. Best checkpoints, early stopping and
`target_val_loss` minimize this same BCE, not RMSE.

`predict-grid` emits **raw logits**, one float32 `[1,Hout,Wout]` file per
real ID. Apply sigmoid externally only if you need probabilities.
