# MLX 0.32 Upgrade

This upgrade set mixlab's tested MLX range to `>=0.32.0 <0.33.0`. The current range
is recorded in `packaging/mlx-tested-range.txt`, which the Homebrew formula and the
macOS packager both enforce. Treat "or newer" as unverified rather than safe: MLX has
changed autodiff behavior in a patch release (0.32.1 made `take_along_axis` reject a
VJP with respect to its indices, breaking MoE and bf16 training until those indices
were wrapped in `stop_gradient`). Run the `-tags mlx` suite before widening the range. The CUDA images pin the exact upstream
release:

```text
tag:    v0.32.4
commit: 36969c094354086e15d2a327a9c50feb20b9cf11
```

This upgrade is the R0 prerequisite for distributed training. It does not add
distributed configuration, process-group initialization, gradient
collectives, or coordinator behavior.

## MLX 0.33 on macOS

The tested range was widened to `<0.34.0` when Homebrew moved `mlx` to 0.33.0. mixlab
built against 0.33.0 without source changes and the `-tags mlx` suite passed on Metal.
The highest-risk upstream change was the `mx::compile` fusion rework, since the trainer's
step, update and eval paths are all compiled. The CUDA images stay on v0.32.4, which is
still inside the range: moving them means re-proving the patches in `docker/patches/`
against the new source and repeating the CUDA smoke.

## Runtime Contract

The native bridge enforces MLX 0.32.0 as its minimum build version. `mixlab
-mode smoke` reports the linked runtime version and requires the communication
backend expected for the platform:

- macOS/Metal: TCP `ring`
- Linux/CUDA: `nccl`

The capability check uses MLX's availability API and does not initialize a
distributed process group.

## CUDA Image Build

MLX treats NCCL as optional and compiles a no-NCCL stub when the library is not
found. NVIDIA's CUDA development image provides CUDA-matched, held NCCL
development/runtime packages. Mixlab preserves that version, validates its
headers and library, and fails the image build unless CMake found `libnccl`.

An MLX upgrade must rebuild the base source layer. Running only
`addarch.Dockerfile` is insufficient because that layer deliberately reuses
the `/opt/mlx` source and object tree from its base image.

Build locally:

```bash
docker build -f docker/base.Dockerfile -t mixlab-cuda-base:mlx-0.32.4 .
docker build -f docker/addarch.Dockerfile \
  --build-arg BASE_IMAGE=mixlab-cuda-base:mlx-0.32.4 \
  --build-arg 'ARCHS=80;86;89;90' \
  -t mixlab-cuda:mlx-0.32.4 .
docker build -f docker/app.Dockerfile \
  --build-arg BASE_IMAGE=mixlab-cuda:mlx-0.32.4 \
  -t mixlab:mlx-0.32.4 .
```

Cloud Build must run the base build before the architecture build. Neither config
has a registry default; pass your own:

```bash
REG=us-central1-docker.pkg.dev/my-project/my-repo
gcloud builds submit \
  --config=docker/cloudbuild-mlx-cuda-base.yaml \
  --substitutions=_REGISTRY_PREFIX=$REG \
  --timeout=14400s .
gcloud builds submit \
  --config=docker/cloudbuild-golf-mlx-cuda.yaml \
  --substitutions=_REGISTRY_PREFIX=$REG,_BASE_IMAGE=$REG/golf-mlx-cuda-base:mlx-0.32.4-go1.27.1 \
  --timeout=14400s .
```

For pre-promotion validation, build the application with versioned tags:

```bash
gcloud builds submit \
  --config=docker/cloudbuild-ci.yaml \
  --substitutions="_REGISTRY_PREFIX=$REG,_MLX_BASE_IMAGE=$REG/golf-mlx-cuda:mlx-0.32.4-go1.27.1,_IMAGE_TAG=mlx-0.32.4-r0,_RUNPOD_TAG=mlx-0.32.4-r0-runpod" \
  .
```

The normal application trigger can promote the dependency by pointing
`_MLX_BASE_IMAGE` at the versioned `golf-mlx-cuda:mlx-0.32.4-go1.27.1` image. Base-image
tags carry the Go version from `go.mod`'s `toolchain` line, so a toolchain upgrade builds
new tags rather than replacing the ones the trigger uses. Its
default `latest` and `runpod` output tags are unchanged.

## Acceptance

Metal:

```bash
go test ./...
go test -tags mlx ./gpu ./train -count=1
go run -tags mlx ./cmd/mixlab -mode smoke
```

CUDA:

```bash
mixlab -mode smoke
go test -tags mlx ./gpu ./train -count=1
```

CUDA release evidence must include the actual runtime output showing MLX
0.32.x and `MLX distributed backend available: nccl`. A successful image build
without a GPU is not enough.

Representative custom primitive coverage must include canonical Mamba-3,
Gated Delta, and TTT-MLP in addition to a plain-attention training smoke.
Checkpoint loading should also be checked in both Metal-to-CUDA and
CUDA-to-Metal directions.
