"""A local paired-grid worker, launcher setup, and single-draw replay."""
import argparse
import hashlib
import json
import platform
import struct
import sys
from pathlib import Path

import numpy as np


def identity():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def environment():
    return {"python": platform.python_version(), "numpy": np.__version__}


def seed_for(seed, epoch, slot):
    payload = b"mixlab.draw.v1\0" + struct.pack("<qQQ", seed, epoch, slot)
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


class Recipe:
    """Translate a template to a fresh location, or replay fixed input arrays."""

    def __init__(self, index, options):
        files = json.loads(index.read_text())["files"]
        self.arrays = [np.load(index.parent / name, mmap_mode="r", allow_pickle=False)
                       for name in files]
        self.fixed = options["fixed"]
        if not self.fixed:
            self.height, self.width = options["search"]

    def draw(self, slot, seed):
        if self.fixed:
            return f"train_{slot}", tuple(a[slot] for a in self.arrays)
        rng = np.random.Generator(np.random.PCG64(seed))
        templates = self.arrays[0]
        i = int(rng.integers(len(templates)))
        z = templates[i] * np.float32(rng.uniform(0.8, 1.2))
        h, w, channels = z.shape
        x = np.zeros((self.height, self.width, channels), dtype="<f4")
        y = np.zeros((self.height-h+1, self.width-w+1, 1), dtype="<f4")
        row, col = rng.integers(y.shape[:2])
        x[row:row+h, col:col+w] = z
        y[row, col] = 1
        weights = np.full_like(y, 0.5 / (y.size-1))
        weights[row, col] = 0.5
        return f"template_{i}", (x, z, y, weights)


def read_header():
    stream = sys.stdin.buffer
    size = stream.read(4)
    if not size:
        return None
    n, = struct.unpack("<I", size)
    if not 0 < n <= 1 << 20:
        raise ValueError("invalid header length")
    return json.loads(stream.read(n))


def write_header(**fields):
    raw = json.dumps(fields, separators=(",", ":")).encode()
    sys.stdout.buffer.write(struct.pack("<I", len(raw)) + raw)
    sys.stdout.buffer.flush()


def serve():
    msg = read_header()
    if (msg["version"], msg["dtype"], msg["layout"]) != (1, "f32le", "NHWC"):
        raise ValueError("unsupported protocol")
    recipe = Recipe(Path(msg["source_manifest"]), msg["options"])
    planes = [np.empty((msg["batch_size"], *shape), dtype="<f4") for shape in msg["shapes"]]
    write_header(version=1, layout="NHWC", dtype="f32le", shapes=msg["shapes"],
                 generator_sha256=identity(), environment=environment())
    while (q := read_header()) is not None:
        sources = []
        for row, (slot, seed) in enumerate(zip(q["slots"], q["seeds"], strict=True)):
            source, arrays = recipe.draw(slot, int(seed))
            for dst, src in zip(planes, arrays, strict=True):
                if src.shape != dst.shape[1:]:
                    raise ValueError(f"shape mismatch at draw {q['epoch']}:{slot}")
                dst[row] = src
            sources.append(source)
        buffers = [memoryview(p[:len(sources)]).cast("B") for p in planes]
        write_header(request=q["request"], epoch=q["epoch"], slots=q["slots"],
                     sources=sources, lengths=[len(b) for b in buffers])
        for b in buffers:
            sys.stdout.buffer.write(b)
        sys.stdout.buffer.flush()


def setup(args):
    root = args.directory
    names = ["inputs", "paired_inputs", "targets", "loss_weights"] if args.fixed else ["paired_inputs"]
    files = [f"train_{name}.npy" for name in names]
    first = np.load(root / files[0], mmap_mode="r", allow_pickle=False)
    options = {"fixed": args.fixed}
    if not args.fixed:
        options["search"] = [11, 14]
    descriptor = dict(version=1, source_manifest="index.json", examples_per_epoch=len(first),
                      seed=args.seed, options=options, environment=environment(),
                      generator_sha256=identity())
    launcher = dict(argv=[sys.executable, "-I", "-B", str(Path(__file__).resolve())],
                    workers=args.workers)
    for name, obj in [("index", {"files": files}), ("generated", descriptor), ("launcher", launcher)]:
        (root / (name + ".json")).write_text(json.dumps(obj, indent=2) + "\n")


def replay(args):
    d = json.loads(args.source.read_text())
    if d["generator_sha256"] != identity() or d["environment"] != environment():
        raise ValueError("generator or runtime changed")
    epoch, slot = map(int, args.draw.split(":"))
    if epoch < 0 or not 0 <= slot < d["examples_per_epoch"]:
        raise ValueError("expected epoch:slot in the descriptor's range")
    recipe = Recipe(args.source.parent / d["source_manifest"], d["options"])
    source, arrays = recipe.draw(slot, seed_for(d["seed"], epoch, slot))
    digest = hashlib.sha256()
    for a in arrays:
        digest.update(np.ascontiguousarray(a, dtype="<f4").tobytes())
    print(json.dumps(dict(id=f"{epoch}:{slot}", source=source, sha256=digest.hexdigest())))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        serve()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        commands = parser.add_subparsers(required=True)
        create = commands.add_parser("setup")
        create.add_argument("directory", type=Path)
        create.add_argument("--workers", type=int, default=2)
        create.add_argument("--seed", type=int, default=42)
        create.add_argument("--fixed", action="store_true")
        create.set_defaults(run=setup)
        draw = commands.add_parser("replay")
        draw.add_argument("source", type=Path)
        draw.add_argument("draw")
        draw.set_defaults(run=replay)
        arguments = parser.parse_args()
        arguments.run(arguments)
