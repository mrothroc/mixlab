"""Emit a paired template-matching config with fan-out init and coupled SGD."""

import argparse
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tiny", action="store_true", help="use the translated-pattern graph"
    )
    parser.add_argument("--batch-size", type=int, help="pairs per update")
    sizing = parser.add_mutually_exclusive_group()
    sizing.add_argument(
        "--manifest", type=Path, help="prepared grid dataset for epoch sizing"
    )
    sizing.add_argument(
        "--generated-data", type=Path, help="use logical draws for epoch sizing"
    )
    parser.add_argument(
        "--epochs", type=int, help="complete passes over the train split"
    )
    args = parser.parse_args()
    source = args.manifest or args.generated_data
    if (source is None) != (args.epochs is None):
        parser.error("supply --epochs with --manifest or --generated-data")
    path = "grid_matching_tiny.json" if args.tiny else "grid_matching_conv5.json"
    cfg = json.loads(Path(__file__).with_name(path).read_text())
    batch = args.batch_size if args.batch_size is not None else (2 if args.tiny else 8)
    if batch < 1:
        parser.error("--batch-size must be positive")
    steps = 25
    if source is not None:
        spec = json.loads(source.read_text())
        records = (spec["examples_per_epoch"] if args.generated_data
                   else spec["splits"]["train"]["sequences"])
        if records < 1 or args.epochs < 1:
            parser.error("expected positive train record and epoch counts")
        steps = args.epochs * ((records + batch - 1) // batch)

    block = cfg["blocks"][0]
    weights = {w["name"]: w for w in block["weights"]}
    for op in block["ops"]:
        if op["op"] != "conv2d":
            continue
        _, kernel, bias = op["inputs"]
        # OHWI: sliced input channels must not change full-layer fan-out.
        out, height, width, _ = map(int, weights[kernel]["shape"])
        weights[kernel]["init"] = {
            "kind": "normal",
            "scale": math.sqrt(2 / (height * width * out)),
        }
        weights[bias]["init"] = {"kind": "zero"}
    cfg["training"] = {
        "objective": "dense_regression",
        "batch_size": batch,
        "steps": steps,
        "seed": 42,
        "optimizer": "sgd_coupled",
        "grid_sgd": {
            "momentum": 0.9,
            "conv_bias_lr_multiplier": 2,
            "norm_scale_lr_multiplier": 2,
        },
        "lr": 0.01,
        "grid_epoch_decay": {"epochs": 50, "final_lr": 0.0001},
        "weight_decay": 0.0005,
        "grad_clip": 0,
        "compute_dtype": "float32",
        "allow_tf32": False,
    }
    print(json.dumps(cfg, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
