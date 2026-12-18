"""Create a paired, translated-pattern matching task using only NumPy."""

import argparse
import json
from pathlib import Path

import numpy as np


def split(out, name, offsets):
    n = len(offsets)
    x = np.zeros((n, 11, 14, 1), dtype=np.float32)
    z = np.zeros((n, 5, 6, 1), dtype=np.float32)
    y = np.zeros((n, 7, 9, 1), dtype=np.float32)
    for i, (row, col) in enumerate(offsets):
        # Asymmetric patterns with a zero border for the padded 3x3 encoder.
        z[i, 1, 1, 0] = 1
        z[i, 1, 4, 0] = 2 + i % 2
        z[i, 3, 2 + i % 2, 0] = 3
        x[i, row : row + 5, col : col + 6] = z[i]
        y[i, row, col] = 1
    arrays = {"inputs": x, "paired_inputs": z}
    if name != "predict":
        # Equal total weight for the true location and all other offsets.
        w = np.full_like(y, 0.5 / (y[0].size - 1))
        w[y == 1] = 0.5
        arrays.update(targets=y, loss_weights=w)
    files = {key: f"{name}_{key}.npy" for key in arrays}
    for key, array in arrays.items():
        np.save(out / files[key], array)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new source directory")
    out = parser.parse_args().directory
    out.mkdir(parents=True)
    rng = np.random.default_rng(42)
    train = split(out, "train", rng.integers([7, 9], size=(17, 2)))
    val = split(out, "val", [(3, 4), (6, 0), (0, 8)])
    predict = split(out, "predict", [(1, 5), (0, 0), (1, 5), (6, 8), (4, 3)])
    for name, splits in [
        ("fit", {"train": train, "val": val}),
        ("predict", {"predict": predict}),
    ]:
        spec = {"layout": "NHWC", "records_per_shard": 2, "splits": splits}
        (out / f"{name}.json").write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    main()
