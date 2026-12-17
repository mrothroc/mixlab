# Cluster composition

Use the [ownership map](README.md) to find the package that owns a change.
Keep wiring here and policy with the owner. Follow the [operator guide](../../docs/cluster-diloco.md)
for externally visible behavior.

For cross-process edits, check the [binary](../../cmd/mixlab-cluster/boundary_test.go)
and [DiLoCo](../../cmd/mixlab-cluster/diloco_boundary_test.go) dependency tests.
Do not import a remote authority into the trainer to simplify an adapter.
