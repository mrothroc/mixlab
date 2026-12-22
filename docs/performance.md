# Performance and profiling

mixlab is optimized for quick architecture iteration. Small configs train in
seconds on Apple Silicon, and the same configs can run on CUDA through Docker.

## Baseline expectation

On Apple M1 Max with Metal, a `d=1024`, `seq_len=1024` model runs at roughly
8.5 seconds per 100 training steps. Smaller models such as `d=128` finish in
seconds.

Use `mixlab -mode count -config model.json` before longer runs to estimate
parameters, FLOPs, model size, and IR op counts.

## MoE execution

The [MoE router](config-reference.md#moe) always selects exactly `top_k`
experts per token. Native MLX can run those assignments in expert order and
then restore token order before combining the results. This saves expert
computation, not checkpoint storage: all weights and optimizer states remain
resident. The dense fallback computes every expert and combines only the
selected outputs. Both paths use the same model, weights and router.

Automatic sparse dispatch requires strict
float32 (`training.allow_tf32: false` or `MLX_ENABLE_TF32=0`), SwiGLU,
`model_dim: 128`, FFN width 256, 16 experts and top-2 routing.
Only these row counts are enabled automatically:

| Device | Training | Evaluation and replay |
| --- | ---: | ---: |
| Apple M1 Max | 128 | 128 or 512 |
| NVIDIA GeForce RTX 4090 | 512 | 128 or 512 |

Rows are the actual batch size times sequence length, including replay
padding. Other devices, shapes and reduced-precision execution stay dense.

Set `MIXLAB_TRACE_MOE=1` before launch to see the first shape and reason
for each path, once each for training and evaluation per process.
`unqualified` means that device and workload have no automatic speedup
policy; `precision` means the strict float32 requirement was not met. To compare
against the reference, rerun in a fresh process with `MIXLAB_MOE_PATH=dense`
instead of the default `auto`. For small strict-FP32 diagnostic comparisons,
`sorted` requests the indexed path within the [probe bounds](../gpu/moe.cpp).
Forced runs are not a speed guarantee. Compare warmed steps at the same
precision and batch size; compilation and expert stacking can outweigh
the savings on small workloads.

## MLX graph tuning

MLX can default to small graph batches on some GPUs. mixlab auto-tunes this
from the model's IR op count, with a larger floor for `gated_deltanet` because
its compact IR scan op expands into many MLX ops. This typically gives about a
10% speedup on GPUs like the A40.

If GPU utilization is still low, override manually:

```bash
MLX_MAX_OPS_PER_BUFFER=2000 MLX_MAX_MB_PER_BUFFER=4000 ./mixlab -mode arch ...
```

Higher values batch more kernels into each graph, reducing dispatch overhead at
the cost of more GPU memory.

## MLX memory bounds

mixlab sets conservative MLX memory limits at training and causal-generation
startup. On Metal's unified-memory systems, the default uses total RAM,
reserves at least 25%, applies an 8 GiB floor capped for small machines, and
sets a smaller cache cap. On CUDA, the default is derived from the selected
GPU's VRAM and current free VRAM, never from host RAM. Mixlab retains MLX's
existing device limit when that limit is valid for the available VRAM;
otherwise it falls back to 75% of available VRAM. The automatic CUDA cache
limit starts at one eighth of available VRAM.

Override with:

```bash
MIXLAB_MLX_MEMORY_LIMIT_MB=32768 MIXLAB_MLX_CACHE_LIMIT_MB=8192 ./mixlab -mode arch ...
```

Disable the limits:

```bash
MIXLAB_DISABLE_MLX_MEMORY_LIMITS=1 ./mixlab -mode arch ...
```

Diagnostics:

```bash
MIXLAB_MLX_MEM_LOG_EVERY=100 MIXLAB_MLX_CLEAR_CACHE_EVERY=500 ./mixlab -mode arch ...
```

`MIXLAB_MLX_MEM_LOG_EVERY` prints the compact telemetry line at the requested
cadence, including MLX memory and best-effort GPU utilization when available.
This also samples utilization without `-pprof-addr` or `-telemetry-out`; neither
flag is required. Sampling happens only when a memory-log line is emitted.
Unavailable utilization remains `gpu_util=n/a` and does not fail training.
The startup memory-limit line reports the selected device, total VRAM, free
VRAM when available, configured limits, and host RAM. Explicit
`MIXLAB_MLX_MEMORY_LIMIT_MB` and `MIXLAB_MLX_CACHE_LIMIT_MB` values are passed
to MLX on both Metal and CUDA and are labeled `env` in that line. If a CUDA
host cannot report device memory, mixlab keeps MLX's own limits rather than
sizing one from host RAM, and says so on that line.

CUDA allocation failures include the native allocator error, configured
memory and cache limits, and the submitted batch shape. A memory limit is an
allocator guideline, not a guarantee that an oversized workload will fit;
reduce `batch_tokens` or sequence length if a correctly bounded run still
exhausts VRAM.

FFT-heavy training paths can need additional temporary headroom. In particular,
S4D `sobolev_filter` may retain frequency-domain intermediates for backward and
can raise peak memory by several GiB even for a small parameter count. If the
reported peak is flat after warmup but a 24 GiB device intermittently fails an
allocation, a practical starting point is:

```bash
MIXLAB_MLX_MEMORY_LIMIT_MB=16000 MIXLAB_MLX_MEM_LOG_EVERY=100 ./mixlab -mode arch ...
```

Treat this as an allocator bound, not a model-memory estimate. Tune it for the
device while leaving room for runtime and display allocations.

## Dense Grid Memory Checks

The pinned CUDA MLX build includes
`docker/patches/mlx-conv-transpose-weight-grad.patch`. For an ungrouped,
unit-kernel-dilation transposed convolution, its weight derivative is the
ordinary-convolution weight derivative with the input and output cotangent
exchanged. The patch uses that identity and MLX's existing patch-matmul path.
Other convolution cases retain the original fallback. Metal is unchanged.

Before this fix, decoder weight backward used generic input-dilated convolution,
which CUDA could not route to cuDNN. Its GEMM fallback materialized a large
unfolded tensor. On the reference two-channel graph at batch 16, the leading
decoder weight-gradient intermediates were:

| Decoder input | Kernel / output channels | Old unfolded scratch | New patch matrix |
|---|---|---:|---:|
| `[16,128,128,80]` | 6x6 / 20 | 11.25 GiB | 0.703 GiB |
| `[16,64,64,100]` | 6x6 / 40 | 3.516 GiB | 0.352 GiB |
| `[16,32,32,200]` | 6x6 / 60 | 1.758 GiB | 0.132 GiB |

These are individual tensor sizes, not simultaneous peaks. Tracing the chosen
cuDNN plans showed workspaces below 0.2 GiB; those were not the multi-GiB culprit.
Model weights, optimizer state, live activations, ordinary-convolution patches,
and CUDA graph/pool retention still consume memory. MLX active/cache counters
do not account for all memory reserved by the CUDA runtime; device-free memory
is therefore reported separately. Smaller graph buffers alone still OOMed.

Delivering the fix requires rebuilding the CUDA base and architecture tiers
before the app image. The app build rejects a base without
`MIXLAB_MLX_CONV_TRANSPOSE_GRAD_FIX=1`; a binary-only update is insufficient.

CUDA dense-regression training probes three full-batch training updates before
the initial full validation pass. These exercise cold compilation and cached
steps with initialized optimizer state. Model weights, optimizer moments, counters and training
step are restored afterward; the data sampler is not advanced. This uses a
temporary CPU copy of model and optimizer state, not a second GPU model. It does
not change batch size, precision, gradient normalization or the training recipe.

`MIXLAB_GRID_MEMORY_PREFLIGHT=0` disables this check; `=1` also enables it on
Metal for debugging. CUDA enables it by default, Metal does not. The check logs
MLX active/cache/peak allocations, available device memory when reported, and
the configured limit. CUDA also reports default-pool reserved/used bytes and
graph reserved/used bytes, when the runtime supports those queries. Used bytes
are included in their corresponding reserved totals; do not add them together
or add MLX counters to pool counters. Samples are non-synchronizing and may
include pending asynchronous frees. Initial device-free memory is retained in
the diagnostic to distinguish pre-existing pressure from growth during the run.
`MIXLAB_MLX_MEM_LOG_EVERY` additionally enables grid training and
validation-phase memory lines. Peaks are process-wide high-water marks, not
per-phase allocation sums. An OOM names initialization, preflight, validation,
or training and includes grid geometry and batch size.

This is a measured startup check, not an exact static memory estimate or a
guarantee against later pressure from other processes. A failed allocation's
observed peak is only the memory successfully allocated before failure, not the
total the run would have required. No automatic lower batch size or mixed
precision fallback is applied.

Low initial device availability adds a suggestion to check other GPU processes;
otherwise OOM guidance starts with allocator/graph reservations and limits.
Neither diagnostic establishes which process owns unaccounted memory.

The explicit synthetic full-resolution acceptance probe runs the shipped graph
at batch 16 and preserves stage-2 freezing and detach boundaries:

```bash
GRID_MEMORY_PROBE=1 GRID_MEMORY_STAGE=1 GRID_MEMORY_STEPS=200 \
  go test -tags mlx ./train -run '^TestGridMemoryProbe$' -count=1 -v
```

Repeat with `GRID_MEMORY_STAGE=2`. Run stages in separate processes so peak and
cache counters are independent. The probe reports validation and training
memory, the first ten losses, and steady-state records/s; it is not a dataset
quality benchmark. It requires a GPU and several GiB of memory and is skipped
in ordinary test runs.

On an otherwise idle 24 GiB CUDA test GPU, add
`GRID_MEMORY_EXPECT_OOM=1` to exercise an intentionally oversized batch of 128.
This separate-process negative test passes only when preflight reports OOM
before validation. Do not run it alongside another GPU workload.

### Reference Acceptance

The FP32 synthetic probe above completed 200 updates per stage on an RTX 4090
(24,564 MiB reported VRAM), including restored preflight and validation at
initialization, step 100 and step 200. No graph-buffer overrides, gradient
accumulation, or reduced precision were used.

| Stage | CUDA MLX peak | Minimum logged device-free | Steady records/s | First-10 loss max abs difference vs Metal |
|---|---:|---:|---:|---:|
| 1 | 10.68 GiB | 6.32 GiB | 129.2 | 6.49e-7 |
| 2 | 12.50 GiB | 2.17 GiB | 100.4 | 8.62e-6 |

The comparison used an M1 Max with MLX 0.32.1 and CUDA MLX 0.32.0 plus the
pinned patch, identical seeded initialization and synthetic inputs. Both stages
pass the spatial oracle tolerance `1e-5 + 1e-4 * abs(reference)`. Ten-step Metal
runs peaked at 8.17/9.21 GiB, respectively. The unpatched CUDA stage-1 run peaked
at 16.51 GiB and failed on its second update with device memory exhausted.
Device-free samples are not a continuous minimum, and throughput is a synthetic
kernel/trainer measurement excluding startup and validation, not dataset I/O.
CUDA graph/cache retention varies between runs; these numbers are evidence for
this workload, not a universal memory requirement.

### CUDA Allocator Recovery

A dataset-backed stage-2 batch-16 run on a 4090 subsequently failed after
roughly 55 updates. Instrumentation reproduced the large accounting gap:
the default CUDA pool reserved 14,816 MiB with only 3,131.5 MiB used after
stage 1, and 17,216 MiB with about 3,044 MiB used during stage 2. CUDA graph
memory was zero. These differences are unused pool backing, not live tensors
or proof of a tensor leak.

The pinned allocator had two defects: it could exceed its cache limit by the
size of the last recycled buffer, and a physical allocation OOM threw without
reclaiming disposable MLX cache or draining asynchronous frees. The follow-up
dependency patch:

- Checks the resulting cache size, including when lowering the limit.
- On allocation OOM, logs the requesting MLX primitive, allocation kind
  (`tensor`, `cudnn-workspace`, or convolution unfold), requested bytes,
  device/stream and device/pool
  counters. These snapshots are taken at the allocation, not only after unwind.
- Evicts cached buffers, waits for allocator free streams, trims unused pool
  backing, then retries. If that still fails, synchronizes the requesting stream,
  reclaims again and performs one final retry (three allocation attempts total).
- Refuses recovery during stream capture; non-OOM and synchronization errors
  fail immediately. Diagnostic-query failures cannot replace the original error.
- Makes explicit cache clearing drain/trim as well; live arrays remain intact.
- Leaves successful allocations asynchronous and does not replay training
  steps or optimizer updates. Real capacity exhaustion still fails normally.

The allocator mutex is released before waiting, and the caller's current CUDA
device is restored. CUDA distinguishes unused reservations from used memory;
pool trimming requires completed frees. See the [CUDA allocator documentation](https://docs.nvidia.com/cuda/archive/12.2.0/cuda-runtime-api/group__CUDART__MEMORY__POOLS.html).
Idle reservations may remain between steps for reuse; the MLX cache limit is
not a hard ceiling on all CUDA reservations. This is not a per-step global
synchronization policy.

Rebuild base, architecture tiers, app, and RunPod with
`MIXLAB_MLX_CUDA_ALLOCATOR_FIX=2`. This is image provenance, not a user opt-in.
Older bases are rejected by downstream builds.
The three-step preflight is still not a long-run memory guarantee.

For a short diagnostic run, `MLX_CUDA_ALLOCATOR_TRACE_MIN_MB=1024` also logs
requests of at least 1 GiB, including cache hits, with `stage=trace-request`.
This permits allocation ownership checks without inducing an OOM. Omit it for
normal training; synchronous memory queries and log IO can affect throughput.
`kind=conv-unfold` identifies the materialized convolution fallback patches,
distinct from `kind=cudnn-workspace`. No workspace cap or algorithm change is
applied by this tracing option.

In the seven-channel, batch-16, 256x256 first-stage grid probe, the recurring
3,460,300,800-byte request is attributed to `op=Reshape kind=tensor`, not
`cudnn-workspace`. Its size is exactly `16 * 256 * 256 * 33 * 5 * 5 * 4`.
This matches the pinned MLX convolution weight-gradient path
(`conv_weight_backward_patches`), which reshapes strided input patches into a
materialized matrix before matmul. A cuDNN workspace cap cannot bound this
tensor. Eliminating it requires a separately validated convolution-gradient
implementation, not an allocator setting. The CUDA pool may reuse its backing;
the tensor exceeds the default MLX cache budget and cannot remain in that cache.

With `-checkpoint-dir`, grid training keeps a rolling known-good recovery bundle
before the first GPU update and at checkpoint cadence (validation cadence when
`-checkpoint-every` is omitted). Memory failure reports its explicit `-resume`
path and writes `recovery/failure.json` without reading failed GPU state.
This bounds lost work to the last saved bundle, not necessarily the last step.
Keep checkpoint storage persistent or upload bundles before deleting a pod.
See [grid recovery](dense-grid.md#memory-failure-recovery).

The stronger, opt-in lifecycle probe uses shuffled synthetic records, masked
pixels, dihedral augmentation, partial training/validation batches, validation
every 25 steps, and checkpoint serialization. Run stages in separate processes:

```bash
GRID_MEMORY_DATASET_PROBE=1 GRID_MEMORY_STAGE=1 \
  GRID_MEMORY_SAVE=/tmp/grid-stage1.safetensors \
  go test -tags mlx ./train -run '^TestGridMemoryDatasetProbe$' -count=1 -v
GRID_MEMORY_DATASET_PROBE=1 GRID_MEMORY_STAGE=2 \
  GRID_MEMORY_INIT=/tmp/grid-stage1.safetensors \
  go test -tags mlx ./train -run '^TestGridMemoryDatasetProbe$' -count=1 -v
```

This requires NumPy for prepare integration and defaults to 200 updates per
stage. `GRID_MEMORY_STEPS` can shorten a diagnostic run, but fewer than 200
updates are not acceptance. Remove the saved stage-1 checkpoint after testing.
`GRID_MEMORY_CHANNELS=7` exercises seven input channels and the corresponding
skip-concatenation widths; omitted keeps the two-channel fixture.

Follow-up acceptance on RTX 4090 (24,564 MiB VRAM), pinned MLX 0.32.0 plus
patches, FP32 and batch 16:

| Stage | Updates | MLX peak | Minimum logged free | Records/s |
|---|---:|---:|---:|---:|
| 1 | 200 | 10,936.3 MiB | 9,313.8 MiB | 114.23 |
| 2, warm-started | 200 | 12,400.1 MiB | 6,579.8 MiB | 81.51 |

Both used changing records, partial batches, validation every 25 updates and
checkpoint writes every 100. The cache stayed within the 2,960.5 MiB configured
limit. Records/s counts real records, not padding; these numbers are not
directly comparable to the repeated-full-batch probe or a real dataset run.
Paired ten-update Metal runs agree within `1e-5 + 1e-4 * abs(reference)`;
maximum differences are 3.50e-7 and 8.82e-6. Using the same stage-1 checkpoint,
the patched/unpatched stage-2 first-ten loss difference is at most 2.70e-8.

The exact reported late OOM did not recur on this synthetic workload even
before the allocator patch. A separate deterministic GPU regression reproduced
the recovery defect: with this process's non-MLX workspace occupying part of
VRAM, unpatched MLX failed despite 4.63 GiB of disposable cache; patched MLX
reclaimed it and succeeded, preserving live data. Explicit clearing returned
the idle pool to zero; an oversized request still failed. CPU tests exercise
the pinned cache/free/clear method bodies, and CUDA spatial forward/gradient,
preflight-restoration and checkpoint-resume tests pass. The requestor's exact
dataset/job remains a deployment confirmation, not a claimed reproduction.

Allocator recovery revision 2 was additionally tested on RTX 4090 with 512
induced OOM/reclaim cycles in one process: all recovered, live data was unchanged,
and final idle pool reserved/used memory was zero. A genuine oversized allocation
failed after the bounded retries. Two independent seven-channel first-stage
synthetic runs of 1,000 updates each passed without allocation retries, with
12,016.5 MiB peak MLX memory and at least 8,605.7 MiB logged device-free memory.
CUDA failed-step recovery reproduced uninterrupted weights, optimizer state,
sampler and losses. These checks do not establish the reported several-run,
50-epoch production acceptance gate; that requires the original dataset/job.

## Dense Grid Pooling

With equal kernel and stride, `max_pool2d` keeps first-maximum tie gradients
using a detached selection mask and reduction. With different strides it
compares strided slices across width then height; the backward sums overlapping
contributions. A 1x1 pool with stride 1 is an identity. Both paths use ordinary
MLX operations. Independent scalar fixtures check values and gradients on ties.

For a repeatable full-resolution training-step benchmark:

```bash
go test -tags mlx ./train -run '^$' \
  -bench '^BenchmarkGridReferenceTraining$' -benchtime=40x -count=2
```

This uses the shipped two-channel stage-one graph at batch 15 with deterministic
synthetic inputs and real forward/backward/AdamW updates. Three warmup updates
are excluded; output reports records/s and peak MLX GiB. It needs several GiB
of GPU memory and excludes data loading, validation and checkpoint I/O. Compare
the same machine and batch size without overlapping GPU workloads; it is not
a dataset-quality benchmark or a guarantee of throughput on another device.

Measured on an M1 Max, FP32, batch 15: the original gather path reached
10.5-10.8 records/s; first-maximum mask reduction plus the 1x1 identity bypass
reached 25.1-25.4 records/s (about 2.4x). Peak MLX memory was 6.68 versus 6.72 GiB.
The baseline used 12 timed updates per repetition and the final measurement 40,
both after three warmup updates and with identical synthetic inputs and optimizer.

## Gated DeltaNet long sequences

On Apple GPUs, a positive `gated_deltanet.scan_chunk_size` selects a native
Metal scan for `d_k <= 64` and `d_v <= 256`. Shapes with `d_k <= 32`,
`d_v <= 32`, and `scan_chunk_size <= 64` use the exact chunk-parallel path:
independent chunk summaries, short forward/reverse chunk-prefix passes, and
parallel chunk replay. Its analytical backward propagates state cotangents
between chunks and recomputes bounded local windows. Larger supported shapes
retain the native recurrent Metal implementation.

The scan checkpoint allocation is:

```text
B * H * ceil(T / W) * d_k * d_v * sizeof(float32)
```

For `B=4`, `H=4`, `T=16000`, `d_k=16`, `d_v=32`, and `W=8`, this is 62.5 MiB
per active scan. The previous MLX-composed path repeatedly updated a full
`[B,H,num_chunks,chunk,d_v]` output while traversing chunks. Its retained
backward graph could grow approximately as `O(B*H*T^2*d_v/chunk)` even though
the recurrence itself is linear. The fallback now concatenates chunk outputs
once and checkpoints the composed scan, while supported Metal shapes avoid
that graph entirely.

The opt-in six-layer bidirectional regression probe uses `D=128`, `H=4`,
`d_k=16`, `d_v=32`, and `T=16000`:

```bash
MIXLAB_GATED_DELTA_LONG_PROBE=1 \
MIXLAB_GATED_DELTA_PROBE_BATCH=4 \
go test -tags mlx ./train -run TestGatedDeltaNetLongSequenceMemoryProbe -count=1 -v
```

All figures below come from one machine, an Apple M1 Max with 64 GiB unified
memory, and are quoted in the `peak_mib` units the probe itself prints so they
can be compared directly against a local run.

The recurrent Metal path peaks near `10,400 MiB` at batch 4 and `19,980 MiB` at
batch 8, and batch 8 completes rather than being terminated for memory
exhaustion. These are complete training-graph peaks, not just the scan
checkpoint allocation.

Memory and throughput do not travel equally. Peak memory is driven by
allocation sizes and reproduces closely on other Apple GPUs at the same shape;
throughput is device-specific and should be re-measured rather than assumed.

At batch 4 the chunk-parallel path measured `22,078 tok/s` against `7,862 tok/s`
for the recurrent fallback, a `2.81x` whole-model speedup, with peaks of
`10,550 MiB` versus `10,400 MiB`. The scan-only benchmark measured `2.69M tok/s`
forward and `535k tok/s` through forward plus backward, versus `670k` and `94k`
for the recurrent path. Run that benchmark with:

```bash
go test -tags mlx ./gpu -run '^$' \
  -bench BenchmarkGatedDeltaScanLongSequence -benchtime=3x -count=1
```

The opt-in comparison benchmark holds the six-layer, bidirectional,
BatchNorm, continuous-classification fixture constant across S4D, canonical
Mamba-3, and Gated DeltaNet. Run each arm in a separate process because MLX
peak memory is a process-wide high-water mark:

```bash
go test -tags mlx ./train -run '^$' \
  -bench 'BenchmarkBidirectionalRecurrentMixersLongSequenceTraining/gated_deltanet$' \
  -benchtime=1x -count=1
```

Replace the final arm with `s4d` or `mamba3_canonical` for the sibling
baselines. The benchmark performs an untimed compile/warmup step before the
measured step and reports `tokens/s` plus `peak-MiB`.

The first Gated DeltaNet step prints the selected training and scan paths,
including solve, backward, and output-accumulation details when applicable.
Debug fallbacks can be selected with:

```bash
MIXLAB_DISABLE_GATED_DELTA_METAL_SCAN=1       # checkpointed MLX scan
MIXLAB_DISABLE_GATED_DELTA_CHUNK_METAL=1      # recurrent Metal scan
MIXLAB_DISABLE_GATED_DELTA_SCAN_CHECKPOINT=1  # raw MLX autodiff fallback
MIXLAB_DISABLE_GATED_DELTA_METAL_SOLVE=1      # MLX triangular solve on Metal
MIXLAB_DISABLE_GATED_DELTA_CUDA_SOLVE=1       # MLX triangular solve on CUDA
```

The full Metal-disable and raw-autodiff switches materially increase
long-sequence memory. The chunk-disable switch keeps bounded memory and is for
performance comparisons or diagnosing the chunk-parallel path.

## Step timing

Add `-timing` to see where each progress interval spends time:

```bash
./mixlab -mode arch -config model.json -train 'data/*.bin' -timing
```

Example output:

```text
[model] [timing] data=1.2ms gpu=142.5ms val=11.3ms log=0.2ms compile=train_hits=24 train_misses=1 sampler_hits=24 sampler_misses=1
```

Fields:

| Field | Meaning |
|-------|---------|
| `data` | Time waiting for the next batch. Should be near zero if prefetch keeps up. |
| `gpu` | Forward, backward, and optimizer time. |
| `val` | Validation loss time. Zero on non-validation steps. |
| `log` | Progress formatting time. |
| `compile` | MLX compiled-graph cache hits and misses when the backend exposes counters. |

If `data` is consistently high, the loader cannot keep up with the GPU. If
`gpu` dominates and `data` is near zero, the training pipeline is healthy.

For RTD/ELECTRA runs, Mixlab keeps replacement sampling vectorized on device
and compiles the generator sampler by default. After the first sampler miss,
steady-state RTD timing should show sampler cache hits. To force the older
eager sampler path for debugging:

```bash
MIXLAB_RTD_EAGER_GENERATOR_SAMPLER=1 ./mixlab -mode arch ...
```

To inspect MLX compiled-graph cache behavior, enable:

```bash
MIXLAB_MLX_COMPILE_LOG=1 ./mixlab -mode arch ...
```

`-timing` gives compact cumulative hit/miss counters at the log cadence.
`MIXLAB_MLX_COMPILE_LOG=1` prints one line per cache event for the main
compiled training step and the categorical sampler.

## Go profiling

mixlab uses standard Go profiling. No extra tooling is needed when profiling is
disabled.

```bash
# CPU profile
./mixlab -mode arch -config my_model.json -train 'data/*.bin' -cpuprofile cpu.prof
go tool pprof -http :8080 cpu.prof

# Memory profile
./mixlab -mode arch -config my_model.json -train 'data/*.bin' -memprofile mem.prof
go tool pprof mem.prof
```

Both flags are safe for real training runs. The output is a standard pprof
file that works with `go tool pprof`, Speedscope, and pprof-compatible viewers.

For live profiling, start the debug server:

```bash
./mixlab -mode arch -config my_model.json -train 'data/*.bin' -pprof-addr 127.0.0.1:6060
```

Then use standard pprof tooling for Go profiles:

```bash
go tool pprof http://127.0.0.1:6060/debug/pprof/profile?seconds=30
go tool pprof http://127.0.0.1:6060/debug/pprof/heap
```

The same server exposes Mixlab runtime telemetry as gauges rather than pprof
profiles:

```bash
curl http://127.0.0.1:6060/debug/mixlab/telemetry | jq .
curl http://127.0.0.1:6060/debug/vars | jq .
```

Throughput and ETA exclude the first complete iteration in each process,
including initial compilation, validation, diagnostics, logging, and checkpoint
work. That iteration displays `tok/s=n/a` and no ETA; JSON telemetry reports
`tokens_per_sec: 0` and `steady_elapsed_seconds: 0` until a subsequent step
completes. This also applies to the first iteration after resuming a checkpoint.
Elapsed wall time still includes startup. Later estimates use cumulative wall
time and actual processed tokens, including periodic validation/checkpoint
overhead, rather than asynchronous GPU collect-call duration.

Telemetry includes current step, loss, learning rate, objective, sequence
length, steady-state tokens/sec, MLX active/cache/peak memory, host RSS, and
best-effort GPU utilization on macOS from `ioreg` and on Linux from
`nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits`.
Both samplers run at the existing telemetry cadence and on live snapshot
requests, with a 750 ms command timeout. Missing tools, driver errors, unsupported
utilization readings (such as `[N/A]`), and timeouts leave `gpu_util=n/a` and omit
`gpu_util_percent` from JSON; they do not fail training. A measured idle device
reports `0%`, which is distinct from an unavailable sample.

The utilization gauge is device-wide. When the sampler exposes multiple GPUs,
it reports the maximum valid reading, matching the macOS behavior. On Linux
this covers the devices exposed by `nvidia-smi`, not a process-specific or
`CUDA_VISIBLE_DEVICES`-filtered measurement. Other processes can contribute to
the reading, and sampling between training steps can miss bursts of work.
Utilization complements kernel-dispatch diagnostics; it alone cannot establish
that a particular Mixlab operation executed on the GPU. See the
[NVIDIA query reference](https://docs.nvidia.com/deploy/nvidia-smi/index.html).

When a training graph
declares active scalar auxiliary losses, it also includes a
`component_losses` object, for example `invariance_loss`, `pll_margin_loss`,
`word_struct_loss`, or `moe_aux_loss`; absent/no-op objectives do not add keys.
Native `ttt_mlp` runs also publish an `extra` object with block-qualified inner
loss before/after update, update norm, state drift, and inner-LR mean/min/max.
The same aggregate values print on a separate `[ttt]` line at normal training
log cadence. These values are sampled after the completed optimizer step by a
separately compiled no-gradient forward on that step's prepared batch. They are
not retained as outputs of every optimizer step, and no per-token or per-chunk
arrays are read back by default. Log steps therefore include one extra forward;
ordinary steps stay on the loss-only compiled graph.
Optimizer telemetry includes committed `optimizer_steps`, cumulative
`skipped_optimizer_steps`, `consecutive_skipped_optimizer_steps`, and
`optimizer_step_skipped` for the current batch.
Mixlab validates the complete persistent optimizer transaction after each
step. If the loss, any gradient, candidate weight, or optimizer moment is
non-finite, the candidate update is discarded atomically and the previous
weights and optimizer state remain active. Raw non-finite gradients are counted
and zeroed before norm clipping so one invalid scalar cannot turn every gradient
and moment into NaN. Three consecutive rejected updates, or one fully
non-finite candidate state, terminate training with an error after restoring
the last committed state. GPU utilization is omitted when the platform does
not expose a no-sudo sampler.

Stateful TTT-MLP inference keeps recurrent arrays on the GPU and compiles graph
variants by chunk fragment and offset. CUDA builds use a fused causal Q/K
convolution primitive with the same bounded-state recurrence and retain a
portable MLX fallback. The 512-through-32k Apple benchmark, CUDA benchmark
command, memory measurements, and reproduction details are in
[TTT-MLP stateful inference](ttt-mlp-stateful-inference.md).

Hugging Face TTT-MLP exports use a vectorized chunk dual form for stateless
forward and fine-tuning, while cached continuation retains the online scan.
For short CPU scoring, PyTorch thread-pool overhead can dominate; use
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` as the starting point for batch-one
evaluation. The exported module does not mutate the application's global
thread settings. Right-padded variable-length batches are supported; left padding
is not compatible with the recurrent position/state contract and is rejected with
`ValueError` rather than scored incorrectly.

HF TTT fine-tuning uses whole-scan activation checkpointing by default. This is
an exact recomputation strategy, not a detached or first-order inner update.
Use Hugging Face's `gradient_checkpointing_disable()` only when sufficient
device memory is available and faster backward execution is more important.
The stateless training path supports `torch.compile(model,
mode="reduce-overhead", fullgraph=True)`. Use fixed-shape batches after the
initial compile and exclude the first forward/backward from timing. The
compile contract checks eager/compiled loss and gradients; the opt-in CUDA
gate compares complete optimizer-step throughput at sequence length 512 and
reports compile latency, peak memory, and best-effort GPU utilization. See
[Hugging Face Export](hf-export.md#ttt-mlp-execution-paths) for the command and
padding constraints.

Mixlab reports analytical forward FLOPs for `ttt_mlp`, but does not report TTT
training-step FLOPs, FLOPs/token, or MFU as precise metrics. The generic
three-times-forward training proxy does not model the inner VJP plus full outer
meta-gradient. Architecture-aware TTT backward accounting is required before
those metrics can be enabled.

### Backward non-finite tracing

For a reproducible finite-forward/non-finite-backward failure, opt into the
per-op backward tracer for a narrow step range:

```bash
MIXLAB_MLX_BACKWARD_TRACE=1 \
MIXLAB_MLX_BACKWARD_TRACE_START=190 \
MIXLAB_MLX_BACKWARD_TRACE_END=192 \
mixlab -mode arch -config model.json -train 'data/train_*.bin'
```

If the start/end variables are omitted, direct tracing is limited to step 1.

For a persistent failure protected by the optimizer circuit breaker, trace the
first retry after a rejected update without perturbing the lead-up:

```bash
MIXLAB_MLX_BACKWARD_TRACE_AFTER_SKIP=1 \
mixlab -mode arch -config model.json -train 'data/train_*.bin'
```

Traced steps run eagerly and inspect every floating-point IR input/output edge.
Mixlab separately reports the earliest op that creates a non-finite forward
output and the highest forward op index whose backward emits a non-finite input
gradient. Diagnostics include op type, edge index/name, non-finite count, and
largest finite magnitude. This is expensive: keep the range small and leave it
disabled for normal training. The optimizer transaction still rejects and
rolls back a bad step.

To keep a time series for plotting, add:

```bash
./mixlab -mode arch -config my_model.json -train 'data/*.bin' -telemetry-out run.telemetry.jsonl
```

The debug server is opt-in and should normally bind to localhost. For remote
runs, prefer SSH tunneling:

```bash
ssh -L 6060:127.0.0.1:6060 user@host
```

Only bind `-pprof-addr 0.0.0.0:6060` on a trusted network, because pprof and
debug endpoints expose process internals.

## Remote GPU profiling

### Native stacks on RunPod Serverless

A Go profile may stop at the cgo boundary rather than identify the C++/MLX/CUDA
operation holding up a run. Capture host-side native thread stacks with GDB
while the process is stalled. This does not capture device-side CUDA stacks.

RunPod supports SSH into running **Serverless** workers: add your public SSH
key to your account, then select the endpoint's **Workers** tab, the affected
running worker, and **Connect** to obtain its SSH command. Follow the
[RunPod worker SSH instructions](https://docs.runpod.io/serverless/development/ssh-into-workers).
Do this before the worker becomes unresponsive; a killed process cannot be
inspected retrospectively. Keeping an active worker available incurs charges.

Prepare debugging tools in a diagnostic image or add this command to the job's
existing `setup` list before training (the shipped image runs as root):

```json
"apt-get update && apt-get install -y --no-install-recommends gdb procps"
```

From that worker's SSH session, identify the affected trainer, then replace
`1234` below with its PID. Choose the process explicitly if several are running.

```bash
pgrep -a -x mixlab
PID=1234
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT=/tmp/mixlab-stacks-$STAMP.txt
ps -L -p "$PID" -o pid,tid,pcpu,stat,wchan:32,comm
timeout --signal=INT --kill-after=5s 30s \
  gdb -nx -batch -p "$PID" \
  -ex 'set pagination off' \
  -ex 'thread apply all bt 64' \
  -ex 'detach' > "$OUT" 2>&1
mkdir -p /runpod-volume/diagnostics
cp "$OUT" /runpod-volume/diagnostics/
```

GDB attachment briefly pauses the process; `detach` releases it. Avoid core
dumps or `bt full` on a memory-constrained worker: plain backtraces are the
first diagnostic, not a copy of tensor contents. These are
[GDB's all-thread backtraces](https://www.sourceware.org/gdb/current/onlinedocs/gdb.html/Backtrace.html).
The normal CLI build retains Go debug information; C++ library symbols depend
on how the dependency image was built.

If GDB reports `ptrace: Operation not permitted`, preserve that error. Root
inside a container does not guarantee attach permission: the worker must
permit ptrace through its security policy/capabilities. Verify attachment on
a short diagnostic run before relying on it for a long run; if unavailable,
use a debugging-capable Pod or coordinate supported access with RunPod rather
than disabling security settings blindly. A second serverless job may land
on another worker and cannot be assumed to inspect the hung one.

For environments where SSH is unavailable, capture must instead be pre-armed
inside that worker. The RunPod handler supports an opt-in committed-step watchdog:

```json
{
  "mode": "arch",
  "timing": true,
  "stall_timeout": 900,
  "stall_dump_dir": "/runpod-volume/diagnostics",
  "telemetry_out": "/runpod-volume/run.telemetry.jsonl"
}
```

Merge these fields into the existing job input. The current RunPod image includes
GDB and procps. The watchdog reads `MIXLAB_PROGRESS_FILE`, a small local JSON file
atomically published after loss collection and optimizer-stat readback. It tracks
increasing `optimizer_steps`, not attempted steps, file mtime, or console traffic.
No GPU calls are needed to detect a stall. The threshold includes first-step
compilation, loader replay, validation, checkpointing and final export; give those
operations enough time. Omitted fields leave watchdog behavior disabled.

The handler sets `MIXLAB_DEBUG_PTRACER_PID` to its own PID. On Linux the trainer
opts into debugging by that parent and its debugger children only, using
`PR_SET_PTRACER`; it does not permit arbitrary attach or change host security
settings. Stricter host policies can still deny GDB. See the kernel's
[Yama ptrace policy](https://www.kernel.org/doc/html/latest/admin-guide/LSM/Yama.html).

On a stall, a unique directory under `stall_dump_dir` contains `stall.json`,
`proc.json`, `native-stacks.txt`, and `nvidia-smi.txt`. GDB is limited to 30 seconds,
64 frames per thread, and bounded captured output; no core dump or tensor readback
is requested. The trainer is then killed and the handler returns an explicit error
with the diagnostic path. Permission errors and timeouts are preserved in the
files. Verify attachment with a short diagnostic run before trusting a long one.
A `post` command cannot capture a still-hung process because it runs only after
the main process finishes; it is not run after a watchdog abort.

Store diagnostics on a mounted persistent volume or retrieve them before the
worker disappears. See [RunPod log retention](https://docs.runpod.io/serverless/development/logs);
dashboard silence alone is not proof the trainer stopped. When reporting a
stall, include the job JSON, exact image digest, native stacks, per-thread CPU,
GPU utilization, and host/container memory readings from the same interval.

### CUDA long-run isolation

MLX v0.32.0's completion worker spun after its first completion; mixlab patched it
locally until MLX v0.32.4 fixed it upstream. `docker/test_mlx_worker.py` compiles
the pinned upstream worker body with stubbed CUDA event delivery, and CI and the
base-image build require the sleep/wakeup behavior, so a future pin cannot bring the
spin back. This proves the idle-spin defect is absent, **not** that it caused the
reported long-run Mamba3 stall.

Rebuild the MLX base, architecture tier, CLI, and RunPod images in that order.
`MIXLAB_MLX_CUDA_WORKER_FIX=1` identifies a base whose worker passed that check;
downstream Dockerfiles reject an older base. Rebuilding only the Go binary/handler cannot
patch an already installed `libmlx.so`. Use staging image tags until a real CUDA
run passes. Build definitions are in [docker/](../docker/README.md).

To isolate graph execution, compare two jobs on the **same patched image and GPU
type**, from the same explicit checkpoint manifest and data. Use separate output
directories and set only `env.MLX_USE_CUDA_GRAPHS` differently: `"1"` versus `"0"`.
Zero bypasses the MLX command encoder's CUDA-graph path; it does not force CPU
execution or disable the Mamba3 CUDA scan. Keep seed, model, batch, LR, graph limits
and memory controls identical. First check short-run loss/throughput and debugger
access, then run beyond 40,000 **new process-local steps**. Preserve the checkpoint's
schedule horizon rather than lowering `training.steps` to a smaller absolute value.
If both arms pass, a previous failure on the old image is supporting evidence, not
a controlled demonstration that the worker patch fixed the hang. If either stalls,
the native stacks and last committed count are the primary evidence.

### Profile files

For RunPod or cloud jobs, generate a signed upload URL, pass the training
command in setup, and upload the profile after the run.

```bash
# Generate a signed URL
gcloud storage sign-url gs://your-bucket/profiles/cpu.prof \
    --http-verb=PUT --duration=1h \
    --impersonate-service-account=your-sa@project.iam.gserviceaccount.com

# Submit RunPod job with profiling
curl -X POST https://api.runpod.ai/v2/YOUR_ENDPOINT/run \
    -H 'Authorization: Bearer YOUR_API_KEY' \
    -d '{
  "input": {
    "setup": [
      "mixlab -mode arch -config /examples/plain_3L.json -train /data/*.bin -cpuprofile /tmp/cpu.prof"
    ],
    "mode": "smoke",
    "post": [
      "curl -X PUT -H '"'"'Content-Type: application/octet-stream'"'"' --data-binary @/tmp/cpu.prof '"'"'SIGNED_URL'"'"'"
    ]
  }
}'

# Download and view locally
gcloud storage cp gs://your-bucket/profiles/cpu.prof .
go tool pprof -http :8080 cpu.prof
```

## Troubleshooting MLX detection

The Makefile auto-detects MLX through:

```bash
python3 -c "import mlx; ..."
```

Run this to inspect the detected path:

```bash
make check-mlx
```

If detection fails because MLX is installed in a virtualenv or another Python:

```bash
make build MLX_PREFIX=$(python3.12 -c "import mlx, os; print(os.path.dirname(mlx.__file__))")

export MLX_PREFIX=/opt/homebrew/lib/python3.12/site-packages/mlx
make build
```
