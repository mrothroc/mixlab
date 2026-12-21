# Generated paired grids

Use a local worker when each epoch should draw new [image pairs](paired-grids.md).
The worker owns decoding, sampling, crops and supervision. Mixlab assigns
draws, checks the tensors and runs the usual optimizer, BatchNorm, validation
and checkpoints. Use ordinary prepared shards instead when you want to
shuffle the same examples.

## Try it

From the checkout with an MLX build, Python 3.10+ and NumPy installed in
the interpreter (not just its user site), use fresh directories:

```bash
python3 examples/grid_matching_data.py pairs
python3 examples/grid_generated.py setup pairs --workers 2
python3 examples/grid_matching_recipe.py --tiny --generated-data pairs/generated.json \
  --epochs 2 > matching.json
mixlab -mode prepare -config matching.json -input-format grid \
  -input pairs/fit.json -prepare-output-dir fit
mixlab -mode arch -config matching.json -train fit/mixlab.dataset.json \
  -generated-data pairs/generated.json -generator-launcher pairs/launcher.json \
  -checkpoint-dir run -checkpoint-every 3 -val-every 9 -timing

# Replay a logical draw, not a step number. Prints its source and tensor digest.
python3 examples/grid_generated.py replay pairs/generated.json 0:3

# Restart from an interior checkpoint, changing only the worker count.
python3 examples/grid_generated.py setup pairs --workers 1
mixlab -mode arch -config matching.json -train fit/mixlab.dataset.json \
  -generated-data pairs/generated.json -generator-launcher pairs/launcher.json \
  -resume run/step_000003.resume.json -checkpoint-dir restarted \
  -checkpoint-every 3 -val-every 9 -timing
```

The [example worker](../examples/grid_generated.py) takes only the templates
from the tiny training fixture. It changes their position and intensity
and generates binary targets and balanced weights. Its optional setup
argument `--fixed` streams the original four arrays by slot for comparisons.
The prepared manifest supplies **only the val split** in generated mode;
training shards in this example are not read. The number of training steps
still comes from the model config. The recipe sizes epochs using the
descriptor, rounding up each epoch separately.

## Local execution

**Inspect the launcher and worker before running them.** Supplying
`-generator-launcher` explicitly authorizes execution with your user
permissions. No sandbox is provided. Mixlab does not run a shell, install
packages, or inherit your normal application environment. Loading a model,
manifest or checkpoint alone never starts a generator. Both CLI paths must
be supplied again on resume. Use single-machine `-mode arch` with paired,
labeled grids, not distributed, managed or race training. Do not set native
grid augmentation or nonzero `grid_loader.read_workers`.

See the three files written by `setup`:

- **generated.json** declares the protocol version, positive logical draws
  per epoch, independent signed 64-bit seed, relative inventory path,
  recipe options object, code SHA-256 and runtime version map. Pin the
  complete sampling policy, decoder and dependencies. Use the same
  descriptor to compare models with compatible geometry.
- **index.json** lists the source files relative to the index, with
  optional recipe metadata such as boxes. List every input. Mixlab hashes
  the index and reads all listed file contents at startup. Do not change
  files, code or runtime in place while training. Workers cannot rely on
  mutable or unlisted inputs for exact replay.
- **launcher.json** contains the positive process count and literal
  `argv`: one absolute self-contained executable, or
  `["/absolute/python", "-I", "-B", "/absolute/worker.py"]`. The pinned
  generator digest is that of the executable or single script. An optional
  `timeout_ms` controls handshakes and individual requests. Keep secrets
  out of all files and diagnostics. The launcher is a local trust decision,
  never part of an exported model.

## Worker protocol

<!-- generated: grid-worker -->

Protocol v1. Control frame limit: 1048576 bytes. Epoch limit: 16777216 draws.

| Object | JSON fields |
|---|---|
| Descriptor | `version`, `examples_per_epoch`, `seed`, `source_manifest`, `options`, `environment`, `generator_sha256` |
| Inventory | `files`, `metadata` |
| Launcher | `argv`, `workers`, `timeout_ms` |
| Host initialization | `version`, `layout`, `dtype`, `shapes`, `batch_size`, `source_manifest`, `options` |
| Worker ready | `version`, `layout`, `dtype`, `shapes`, `generator_sha256`, `environment` |
| Host batch | `request`, `epoch`, `slots`, `seeds` |
| Worker batch | `request`, `epoch`, `slots`, `sources`, `lengths` |

<!-- end: grid-worker -->

Use stdin/stdout exclusively for the protocol. Each control message is
a little-endian uint32 byte count then exactly that many UTF-8 JSON bytes.
Flush each message. No JSON lines, compression or base64. Send diagnostic
text to stderr; the trainer keeps only a bounded prefix for errors.

1. The host sends initialization with the absolute inventory path, options,
   capacity, layout `NHWC`, dtype `f32le`, and four per-row shapes
   `[height,width,channels]` in the order **inputs, paired_inputs, targets,
   loss_weights**. The response maps have one channel. Reply with the same
   schema, your entrypoint digest and actual runtime version map.
2. Each batch request carries a stream-local integer request number,
   zero-based epoch, ordered integer slots and corresponding unsigned
   64-bit seeds as decimal strings. A process handles one request at a time.
   Use independent randomness for each draw. Do not seed from the worker,
   arrival order, model, process RNG, request number or clock.
3. Return the identical number, epoch and slots, one nonempty source ID
   string per row and four integer byte lengths. Immediately write the four
   raw contiguous little-endian FP32 planes, with a leading axis equal to
   the number of requested slots, **not** the batch capacity. Do not send
   row padding. All values must be finite; targets are binary and weights
   nonnegative. Training requires some positive weight in each batch.
4. EOF on stdin means shutdown. Exit successfully without more output.
   Worker failure, timeout, wrong identity, wrong order or malformed data
   fails the run; there is no automatic retry or substitution.

## Replay and capacity

The draw ID is `epoch:slot`, where slot is the shuffled logical index,
not the ordinal within the epoch. Sources may repeat. The seed is the first
eight SHA-256 digest bytes interpreted as an unsigned little-endian integer.
Hash the ASCII bytes `mixlab.draw.v1`, one NUL byte and three little-endian
64-bit words (data seed in two's complement, epoch, slot). The example's
`seed_for` and `Recipe.draw` implement replay. Its digest covers the four
row tensors in wire order; compare against saved hashes only on an unchanged
source inventory.

`training.grid_loader.prefetch_batches` controls speculation. A batch
reserves one slot through dispatch, decoding, reordering and consumption.
The window holds at most the configured depth plus the current batch;
the worker count cannot exceed this window. Depth zero is synchronous.
The last batch keeps all remaining draws and pads unused rows with zeros.
The next epoch's LR starts on the next batch. Monitor loader startup,
decoded pool, scratch, maximum worker RSS, reordered batches and
[training vs wall throughput](dense-grid.md#loader-and-throughput).
The pool is not a RAM limit for recipe code or OS caches.

Only the consumed sampler is saved. Resume discards speculative work;
worker count, depth and deadlines may change. Keep data, sampling options,
epoch length, protocol, entrypoint, interpreter, dependencies, validation
content and model/schedule compatible. Mixlab checks component hashes and
the runtime handshake; it cannot prove a worker is deterministic or that
a claimed version identifies a particular native library build. Use the
same deterministic backend to compare model tensors. On failure, use the
reported completed bundle with the same flags. Final validation-only
recovery checks static identity but starts no workers.
