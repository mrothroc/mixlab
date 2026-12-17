# Where managed training runs

`mixlab-cluster` composes services. The supervised `mixlab` child runs the
numerical engine. For setup and commands, use the [cluster quickstart](../../docs/cluster-quickstart.md)
or [managed DiLoCo](../../docs/cluster-diloco.md). This page traces the native
implementation, not an alternative deployment.

## Trace a submission

1. [Discovery](../../discovery/README.md) supplies hints. [Trust](../../trust/README.md)
   authenticates identities; [recruitment](../../recruitment/README.md) checks
   capabilities. Selection is not a lease. The [node](../../nodeagent/README.md)
   must still recheck resources, the installed build and the local data.
2. For [DDP](../../cmd/mixlab-cluster/submit_unix.go), follow the fixed rank
   assignments and [agent relay](node_relay.go). For [DiLoCo](../../cmd/mixlab-cluster/submit_diloco_unix.go),
   follow [admission](../../admission/README.md) through commit or compensation.
   An independent learner is not a single-rank DDP group.
3. The [installed coordinator](diloco_coordinator.go) connects the
   [service loop](diloco_service.go) to [model maintenance](diloco_models.go).
   The service outlives the submit request. The [round model](../../coordinator/README.md)
   decides which updates count; the [allocation keeper](../../coordinator/nodeleases/README.md)
   renews and releases the original allocations.
4. [Worker hosting](../../workerhost/README.md) owns the child, not the round.
   The [local dispatcher](../../workercontrol/local/README.md) connects the
   [trainer entry point](../../cmd/mixlab/managed_learner.go) to the
   [node relay](node_learner_runtime_unix.go). Remote credentials stay with
   the agent. The [learner](../../learner/README.md) calls the
   [local training engine](../../train/local_learner.md).

## Trace a retry

- **Did admission commit?** Check the admission journal and coordinator fence
  before compensating. A lost response does not establish failure.
- **Did the child stop?** Follow [node evidence](node_learner_recovery.go)
  and [coordinator recovery](diloco_runtime_recovery.go). A connection error
  alone is not proof of exit. A new attempt must not change the learner's
  numerical replay identity.
- **Were bytes or an update accepted?** The [artifact gateway](../../coordinator/artifactapi/README.md)
  accounts for authorized transfers. The [round repository](../../coordinator/local/README.md)
  commits semantic receipts. A completed learner retries its saved update
  rather than repeating training. See [recovery behavior](../../docs/cluster-diloco.md#state-retention-and-recovery).
