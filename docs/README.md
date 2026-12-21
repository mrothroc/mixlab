# mixlab docs

Use this page to choose the shortest path for the task at hand. The root
[README](../README.md) remains the installation and first-run guide.

## Start By Task

| Task | Start here | Then use |
|------|------------|----------|
| Train, predict or export continuous spatial grids | [Dense grid regression](dense-grid.md) | [Staged reference and export maps](../examples/grid_unet_reference/README.md) |
| Learn a binary response map from two images | [Paired grids](paired-grids.md) | [Tiny graph](../examples/grid_paired_tiny.json) |
| Generate fresh image pairs each epoch | [Generated paired grids](generated-grids.md) | [Local worker and replay](../examples/grid_generated.py) |
| Locate a template in a search image | [Template matching](paired-grids.md#template-matching) | [Tiny matcher](../examples/grid_matching_tiny.json) |
| Extract frozen grid features | [Feature maps](dense-grid.md#frozen-feature-maps) | [Candidate embeddings](paired-grids.md#candidate-embeddings) |
| Prepare text, JSONL, records, FASTA, continuous arrays, or codec tokens | [Data preparation](data.md) | [Prepare CLI](cli-prepare.md), [continuous input](continuous-input.md), and [discrete codebooks](discrete-codebooks-input.md) |
| Choose an architecture or objective | [Architecture guide](architecture.md) | [Model](config-model.md), [blocks](config-blocks.md), and [training](config-training.md) guides |
| Check a config without a GPU | `mixlab -mode validate -config model.json` | [Configuration reference](config-reference.md) |
| Count parameters and estimated compute | `mixlab -mode count -config model.json` | [Count and eval CLI](cli-eval.md) |
| Audit optimizer coverage, rates, and decay | `mixlab -mode optimizer-report -config model.json` | [Optimizer report](cli.md#optimizer-report) |
| Inspect state ownership and execution capabilities | `mixlab -mode inspect-contract -config model.json` | [State and execution contracts](state-execution-contracts.md) |
| Train, compare, or resume runs | [Training CLI](cli-train.md) | [Performance](performance.md) |
| Train across a fixed group of Macs or CUDA GPUs | [Distributed training](distributed-training.md) | [Hardware acceptance](distributed-r1-hardware-acceptance.md) |
| Decide whether training across several machines will be faster | [When distributed training helps](distributed-when.md) | [Managed clusters](cluster-quickstart.md) |
| Enroll Macs into a managed cluster and train across them (experimental) | [Managed clusters: getting started](cluster-quickstart.md) | [Node hosting](cluster-agent.md) and [enrollment](cluster-enrollment.md) |
| Run cluster services without open terminals, upgrade, or diagnose unavailable nodes (experimental) | [Background services](cluster-services.md) | [Signed macOS distribution](macos-distribution.md) |
| Manage cluster roles over non-interactive SSH without a GUI session (experimental; an alternative to GUI-approved services that needs an administrator network allowlist) | [Administrator-allowlisted headless setup](cluster-headless.md) | [Network evidence and limits](cluster-network-evidence.md), [hosting support matrix](feature-matrix.md#managed-cluster-hosting) |
| Configure a durable coordinator and submit a fixed-cohort DiLoCo run (experimental) | [Managed DiLoCo](cluster-diloco.md) | [Background services](cluster-services.md) and [config contract](config-reference.md#diloco-contract-preview) |
| Trace a managed submission or recovery in code | [Cluster ownership map](../internal/clusterapp/README.md) | [Learner replay](../learner/README.md) and [round commits](../coordinator/README.md) |
| Evaluate or score checkpoints | [Count and eval CLI](cli-eval.md) | [Feature matrix](feature-matrix.md) |
| Generate causal or diffusion samples | [Generation CLI](cli-generate.md) | [Grammar constraints](grammar-constrained-generation.md) |
| Export to Hugging Face | [HF export workflow](hf-export.md) | [HF support matrix](hf-export-support-matrix.md) |
| Reproduce a complete workflow | [Recipes](recipes.md) | [Example configs](../examples/README.md) |
| Add blocks or custom IR | [Architecture guide](architecture.md) | [Advanced config](config-advanced.md) and [custom ops](config-reference.md#custom-blocks) |

## Canonical References

These documents define the public user-facing contract:

| Document | Scope |
|----------|-------|
| [CLI index](cli.md) | Modes, common conventions, and links to mode-specific flags. |
| [Configuration reference](config-reference.md) | Public JSON fields, defaults, validation rules, and custom ops. |
| [Feature matrix](feature-matrix.md) | Lifecycle support across training, native runtime, and HF export. |
| [HF support matrix](hf-export-support-matrix.md) | Detailed Hugging Face export compatibility. |
| [Examples index](../examples/README.md) | Maintained starting configs and selection guidance. |
| [LLM index](../llms.txt) | Compact retrieval map and config-generation rules for automated clients. |

Run mode-specific help for the installed version:

```bash
mixlab -mode MODE -h
```

## Specialized Guides

- [Canonical Mamba-3](canonical_mamba3.md)
- [S4D diagonal state-space block](s4d.md)
- [Recurrent dynamics optimizer policy](dynamics-optimizer-policy.md)
- [Continuous sequence input](continuous-input.md)
- [Image patch input and training augmentation](image-patches.md)
- [Discrete multi-codebook input](discrete-codebooks-input.md)
- [TTT-MLP stateful inference](ttt-mlp-stateful-inference.md)
- [Block-diffusion experiments](diffusion-experiments.md)
- [Grammar-constrained generation](grammar-constrained-generation.md)
- [Performance, memory, and profiling](performance.md)

## Maintainer And Design Records

These explain implementation decisions and release evidence; they are not the
primary user contract:

- [Distributed (DDP) training — current state and contributor guide](distributed-training.md)
- [R1 DDP hardware acceptance](distributed-r1-hardware-acceptance.md)
- [Block-diffusion design](block-diffusion-design.md)
- [Block-diffusion release verification](block-diffusion-release-verification.md)
- [Reference parity audit](reference-parity-audit-2026-06.md)
- [CUDA long-run hang investigation](mamba3-cuda-hang-investigation.md)
- [Release process](releasing.md)
- [Experimental signed macOS distribution candidates](macos-distribution.md)
- [Managed clusters: getting started (experimental)](cluster-quickstart.md)
- [Background cluster services, upgrades and diagnostics](cluster-services.md)
- [Experimental cluster trust setup](cluster-initialization.md)
- [Experimental cluster enrollment](cluster-enrollment.md)
- [Cluster rekey and reenrollment](cluster-rekey.md)
- [Experimental node hosting](cluster-agent.md)

Public config fields and CLI flags are checked against the documentation by the
Go test suite. Prefer updating the canonical references instead of adding a
second description with different defaults.
