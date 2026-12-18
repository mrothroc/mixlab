"""Independent CPU FP32 comparison for TestGridMatchingParity only."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

# FP32 reductions include a 9,248-term dot product and statistics over
# 30,258 activations. Guard full maps (including high-gain cold eval) by
# scaled L2. Gradients can change at a few near-tied pool/ReLU boundaries.
# The floor avoids treating a cancellation residual as a relative error.
FORWARD = 2e-4
BACKWARD = 1e-2


def fixture(source, trace):
    expected = json.loads((source / "tensor-sha256.json").read_text())
    state = {}
    with np.load(source / "starting.npz", allow_pickle=False) as archive:
        for k in archive.files:
            value = archive[k]
            digest = hashlib.sha256(value.tobytes()).hexdigest()
            state[k] = torch.from_numpy(value)
            if digest != expected[k] or not torch.equal(
                state[k], trace.pop("initial." + k)
            ):
                raise AssertionError("starting tensor mismatch: " + k)
            print("INPUT initial." + k, digest)
    batches = {}
    for split, keys in (("train", ("1.", "2.", "3.")), ("val", ("val.",))):
        for k, name in (
            ("x", "inputs"),
            ("z", "paired_inputs"),
            ("target", "targets"),
            ("mask", "loss_weights"),
        ):
            value = np.load(source / f"{split}_{name}.npy", allow_pickle=False)
            print(f"INPUT {split}_{name}", hashlib.sha256(value.tobytes()).hexdigest())
            for i, prefix in enumerate(keys):
                batch = torch.from_numpy(value[2 * i : 2 * i + 2])
                if not torch.equal(batch, trace.pop(prefix + k)):
                    raise AssertionError("batch mismatch: " + prefix + k)
                batches[prefix + k] = batch
    return state, batches


def main(path, source):
    torch.set_num_threads(2)
    trace = load_file(path, device="cpu")
    print(f"torch={torch.__version__} forward={FORWARD} backward={BACKWARD}")
    state, batches = fixture(source, trace)
    params = [k for k in state if not k.startswith(("mean", "sigma"))]
    velocity = {k: torch.zeros_like(state[k]) for k in params}
    print(
        "parameters",
        sum(state[k].numel() for k in params),
        "buffers",
        sum(v.numel() for k, v in state.items() if k not in params),
    )

    def check(name, ref, tol=FORWARD):
        actual = trace.pop(name)
        ref = ref.detach()
        if ref.shape != actual.shape:
            raise AssertionError((name, ref.shape, actual.shape))
        delta = actual.double() - ref.double()
        maximum = delta.abs().max().item()
        error = delta.norm().item() / max(1, ref.double().norm().item())
        print(f"TRACE {name} {maximum:.8g} {error:.8g}")
        if not error <= tol:
            raise AssertionError(f"{name}: scaled L2 {error} > {tol}")

    def nhwc(t):
        return t.permute(0, 2, 3, 1)

    def activation(name, values, layer):
        observed = trace[name].permute(0, 3, 1, 2)
        changed = (observed > 0) != (values > 0)
        flips = 0
        if layer <= 2:
            stride = 2 if layer == 1 else 1
            _, a = F.max_pool2d(observed, 3, stride, return_indices=True)
            _, b = F.max_pool2d(values.detach(), 3, stride, return_indices=True)
            flips = int((a != b).sum())
        print(f"SWITCH {name} relu={int(changed.sum())} pool={flips}")
        check(name, nhwc(values))

    def forward(roots, train):
        observations = {}

        def norm(t, w, index):
            if train:
                mu = t.mean((0, 2, 3))
                centered = t - mu[None, :, None, None]
                sigma = (centered.square().mean((0, 2, 3)) + 1e-5).sqrt()
                observations.setdefault("mean" + index, []).append(mu.detach())
                observations.setdefault("sigma" + index, []).append(sigma.detach())
            else:
                mu, sigma = state["mean" + index], state["sigma" + index]
                centered = t - mu[None, :, None, None]
            return (
                centered
                / sigma[None, :, None, None]
                * w["gain" + index][None, :, None, None]
                + w["offset" + index][None, :, None, None]
            )

        def tower(side):
            t = batches[(key if train else "val.") + side].permute(0, 3, 1, 2)
            w = roots[side]
            for i in range(1, 6):
                n = str(i)
                # Native OHWI -> Torch OIHW. Preserve the per-group input width.
                kernel = w["k" + n].permute(0, 3, 1, 2)
                t = F.conv2d(
                    t,
                    kernel,
                    w["b" + n],
                    stride=2 if i == 1 else 1,
                    groups=2 if i in (2, 4, 5) else 1,
                )
                if train and i in (1, 5):
                    check(key + side + "conv" + n, nhwc(t))
                if i == 5:
                    break
                t = norm(t, w, n).relu()
                if train:
                    activation(key + side + "relu" + n, t, i)
                if i <= 2:
                    t = F.max_pool2d(t, 3, stride=2 if i == 1 else 1)
                    if train:
                        check(key + side + "pool" + n, nhwc(t))
            return t

        x, z = tower("x"), tower("z")
        # One ordinary convolution per example, independent of native packing.
        response = torch.cat(
            [F.conv2d(a[None], b[None]) for a, b in zip(x, z, strict=True)]
        )
        if train:
            check(key + "response", nhwc(response))
        logits = nhwc(norm(response, roots["response"], "_response"))
        check(key + ("logits" if train else "eval"), logits)
        return logits, observations

    def bce(logits, prefix):
        return F.binary_cross_entropy_with_logits(
            logits,
            batches[prefix + "target"],
            weight=batches[prefix + "mask"],
            reduction="sum",
        ) / len(logits)

    for step in (1, 2):
        key = f"{step}."
        roots = {side: {} for side in ("x", "z", "response")}
        for k in params:
            for side in ("response",) if k.endswith("_response") else ("x", "z"):
                roots[side][k] = state[k].clone().requires_grad_()
        logits, observations = forward(roots, True)
        loss = bce(logits, key)
        check(key + "loss", loss.reshape(1))
        loss.backward()
        for k in params:
            if k.endswith("_response"):
                g = roots["response"][k].grad
            else:
                gx, gz = roots["x"][k].grad, roots["z"][k].grad
                check(key + "x." + k, gx, BACKWARD)
                check(key + "z." + k, gz, BACKWARD)
                g = gx + gz
            check(key + "joint." + k, g, BACKWARD)
            decay = 0.0005 if k.startswith("k") else 0
            velocity[k] = 0.9 * velocity[k] + (g + decay * state[k])
            check(key + "velocity." + k, velocity[k], BACKWARD)
            lr = 0.02 if k.startswith(("gain", "b")) else 0.01
            state[k] = state[k] - lr * velocity[k]
            check(key + "after." + k, state[k])
        for k, obs in observations.items():
            rate = 0.3 if k.endswith("_response") else 0.05
            state[k] = (1 - rate) * state[k] + rate * torch.stack(obs).mean(0)
            check(key + "after." + k, state[k])
        validation, _ = forward(dict.fromkeys(roots, state), False)
        check(key + "val_loss", bce(validation, "val.").reshape(1))
    if trace:
        raise AssertionError(list(trace))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
