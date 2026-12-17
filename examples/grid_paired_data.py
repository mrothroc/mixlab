"""Make a small, deterministic NHWC paired-grid task. Only NumPy is needed."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new source directory")
    out = parser.parse_args().directory
    out.mkdir(parents=True)
    rng = np.random.default_rng(42)

    def split(name, n):
        x = rng.standard_normal((n, 4, 5, 1), dtype=np.float32)
        z = rng.standard_normal((n, 2, 3, 1), dtype=np.float32)
        arrays = {"inputs": x, "paired_inputs": z}
        if name == "predict":
            # Two independent interventions relative to record 0.
            x[1:] = x[0]
            z[1:] = z[0]
            x[1, 1, 1] += 2
            z[2, 0, 1] += 2
        else:
            y = (x[:, 1:3, 1:4] + z > 0).astype(np.float32)
            w = np.full_like(y, 0.2)
            w[:, -1, -1] = 0
            arrays.update(targets=y, loss_weights=w)
        files = {key: f"{name}_{key}.npy" for key in arrays}
        for key, array in arrays.items():
            np.save(out / files[key], array)
        return files

    for name, splits in [
        ("fit", {"train": split("train", 5), "val": split("val", 3)}),
        ("predict", {"predict": split("predict", 3)}),
    ]:
        spec = {"layout": "NHWC", "records_per_shard": 2, "splits": splits}
        (out / f"{name}.json").write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    main()
