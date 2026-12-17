# Working in Mixlab

Read [project conventions and verification](CLAUDE.md) first. Follow its
subsystem links for the code you touch. For user-facing changes, start at
the [documentation index](docs/README.md).

- Distributed training: distinguish [collective training](docs/distributed-training.md)
  from [managed DiLoCo](docs/cluster-diloco.md). For implementation work,
  follow the [cluster ownership map](internal/clusterapp/README.md).
- When resuming a staged release, check the maintainer's planning workspace
  and its `AGENTS.md` for the current decision and stop point. Do not infer
  approval from a prototype or a passing test.

Keep private plans, deployment identifiers and review evidence out of this
public tree. Document shipped behavior here; link to the source of changing
limits instead of copying them into multiple guides.
