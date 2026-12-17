"""Streaming fixed-shape grid records. Layout is documented in docs/dense-grid.md."""
import hashlib
import json
import os
import re
import struct
import tempfile
from pathlib import Path

import numpy as np

GRID_MASK_MAGIC = 20261204
GRID_MASK_VERSION = 3
GRID_MASK_FORMAT = f"mixlab_grid_shard_v{GRID_MASK_VERSION}"
GRID_MASK_HEADER_WORD = 10
MASK_LAYOUTS = {"shared": 1, "per_target": "target_channels"}
GRID_PAIR_MAGIC = 20261217
GRID_PAIR_VERSION = 4


def _mask_channels(mask, n, ct, h, w):
    allowed = {ct if planes == "target_channels" else planes for planes in MASK_LAYOUTS.values()}
    if mask.ndim != 4 or mask.shape[0] != n or mask.shape[1] not in allowed or mask.shape[2:] != (h, w):
        raise ValueError("grid masks require shared [N,1,H,W] or per-target [N,Ct,H,W] shape")
    return mask.shape[1]


def _needs_target_masks(source, splits):
    # Inspect only mmap headers. Keep one artifact version even with mixed layouts.
    for entry in splits.values():
        if isinstance(entry, dict) and "masks" in entry:
            mask = np.load(source.parent / entry["masks"], mmap_mode="r", allow_pickle=False)
            if mask.ndim == 4 and mask.shape[1] > 1:
                return True
    return False


def _strict_keys(value, allowed, scope):
    if not isinstance(value, dict) or set(value) - set(allowed):
        raise ValueError(f"{scope}: invalid/unknown fields")


def _validate_record_size(c, h, w, ct, dtype, vector_dim=0, mask_channels=None):
    elements = h * w * (c + ct)
    size = elements * (4 if dtype == "float32" else 2)
    if ct > 0:
        size += ((h * w + 7) // 8) * (1 if mask_channels is None else mask_channels)
    size += vector_dim * 4
    if elements > 2**31 - 1 or not 0 <= vector_dim <= 2**31 - 1 or size > 512 << 20:
        raise ValueError("grid dimensions overflow")


def _grid_array(source, entry, key, layout):
    if key not in entry:
        return None
    array = np.load(source.parent / entry[key], mmap_mode="r", allow_pickle=False)
    if layout == "NHWC":
        if array.ndim != 4:
            raise ValueError(f"{key} must have rank 4 for NHWC")
        return array.transpose(0, 3, 1, 2)
    return array


def _paired_geometry(x, z, y, weights):
    n = len(x)
    if z.ndim != 4 or z.shape[0] != n or min(z.shape) <= 0 or z.dtype not in (np.float16, np.float32):
        raise ValueError("paired_inputs require floating images with the same record count")
    if (y is None) != (weights is None):
        raise ValueError("paired grids require both targets and loss_weights or neither")
    geometry = {"paired_channels": z.shape[1], "paired_height": z.shape[2], "paired_width": z.shape[3]}
    elements = x[0].size + z[0].size
    if y is not None:
        if (y.ndim != 4 or y.shape[:2] != (n, 1) or min(y.shape) <= 0
                or y.dtype not in (np.float16, np.float32) or weights.shape != y.shape
                or weights.dtype != np.float32):
            raise ValueError("paired targets and float32 loss_weights must match [N,1,Hout,Wout]")
        geometry.update(target_height=y.shape[2], target_width=y.shape[3])
        elements += 2 * y[0].size
    if elements * 4 > 512 << 20:
        raise ValueError("paired grid record exceeds 512 MiB limit")
    return geometry


def _write_pair(f, x, z, y, weights, j, record_id):
    for image in (x[j], z[j]):
        if not np.isfinite(image).all():
            raise ValueError(f"nonfinite paired grid image at record {record_id!r}")
        f.write(image.astype("<f4", copy=False).tobytes(order="C"))
    if y is not None:
        if not ((y[j] == 0) | (y[j] == 1)).all():
            raise ValueError(f"expected binary targets at record {record_id!r}")
        if not np.isfinite(weights[j]).all() or (weights[j] < 0).any():
            raise ValueError(f"invalid loss_weights at record {record_id!r}")
        f.write(y[j].astype("<f4", copy=False).tobytes(order="C"))
        f.write(weights[j].astype("<f4", copy=False).tobytes(order="C"))


def prepare_grid(source, output):
    source = Path(source)
    spec = json.loads(source.read_text())
    _strict_keys(spec, ("dtype", "records_per_shard", "splits", "normalization", "layout"), "grid source")
    dtype = spec.get("dtype", "float32")
    if dtype not in ("float32", "float16"):
        raise ValueError("grid dtype must be float32 or float16")
    per_shard = spec.get("records_per_shard", 64)
    if not isinstance(per_shard, int) or not 1 <= per_shard <= 100000:
        raise ValueError("invalid records_per_shard")
    splits = spec.get("splits")
    if not isinstance(splits, dict) or not splits:
        raise ValueError("grid source requires explicit splits")
    paired = any(isinstance(e, dict) and "paired_inputs" in e for e in splits.values())
    layout = spec.get("layout", "NCHW")
    if layout not in ("NCHW", "NHWC") or ("layout" in spec and not paired):
        raise ValueError("layout requires paired grids and must be NCHW or NHWC")
    if paired and (dtype != "float32" or "normalization" in spec):
        raise ValueError("paired grids use float32 storage without normalization metadata")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("grid prepare output directory must be empty")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"format": "mixlab.dataset", "version": 1, "representation": "grid", "modality": "image",
                "feature_dtype": dtype, "shard_format": "mixlab_grid_shard_v1",
                "task": {"type": "dense_regression"}, "splits": {}}
    geometry = None
    provenance = {"groups": {}}
    created = []
    try:
        target_masks = not paired and _needs_target_masks(source, splits)
        for split, ent in splits.items():
            if not re.fullmatch(r"[a-z][a-z0-9_]*", split):
                raise ValueError("invalid grid split name")
            extras = ("paired_inputs", "loss_weights") if paired else ("masks", "vectors")
            _strict_keys(ent, ("inputs", "targets", "ids", "groups", *extras), f"split {split}")
            if "inputs" not in ent or (paired and "paired_inputs" not in ent):
                raise ValueError(f"split {split}: missing input image array")
            x = _grid_array(source, ent, "inputs", layout)
            if x.ndim != 4 or min(x.shape) <= 0 or x.dtype not in (np.float32, np.float16):
                raise ValueError("grid inputs require finite floating [N,C,H,W]")
            n, c, h, w = x.shape
            vectors = _grid_array(source, ent, "vectors", layout)
            vector_dim = 0
            if vectors is not None:
                if vectors.ndim != 2 or vectors.shape[0] != n or vectors.shape[1] < 1 or vectors.dtype != np.float32:
                    raise ValueError(f"split {split}: vectors require float32 [N,S] with S >= 1 matching inputs")
                vector_dim = vectors.shape[1]
                with open(source.parent / ent["vectors"], "rb") as f:
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        digest.update(chunk)
                provenance.setdefault("vectors", {})[split] = {
                    "name": Path(ent["vectors"]).name, "sha256": digest.hexdigest(), "width": vector_dim}
            y = _grid_array(source, ent, "targets", layout)
            mask = _grid_array(source, ent, "masks", layout)
            ct = 0 if y is None else y.shape[1] if y.ndim == 4 else 0
            current = {"channels": c, "height": h, "width": w, "target_channels": ct}
            if paired:
                z = _grid_array(source, ent, "paired_inputs", layout)
                weights = _grid_array(source, ent, "loss_weights", layout)
                current.update(_paired_geometry(x, z, y, weights))
                if split in ("train", "val") and y is None:
                    raise ValueError(f"split {split}: paired training and validation require targets")
            else:
                if (y is None) != (mask is None):
                    raise ValueError("targets and masks must be supplied together")
                if y is not None and (ct <= 0 or y.shape != (n, ct, h, w)
                                      or y.dtype not in (np.float32, np.float16)):
                    raise ValueError("grid targets/masks shape or dtype mismatch")
                mask_channels = 0 if mask is None else _mask_channels(mask, n, ct, h, w)
                _validate_record_size(c, h, w, ct, dtype, vector_dim, mask_channels)
            if vector_dim:
                current["vector_dim"] = vector_dim
            if geometry is not None and current != geometry:
                raise ValueError("grid split geometry mismatch")
            geometry = current
            if "normalization" in spec:
                norm = spec["normalization"]
                _strict_keys(norm, ("fit_split", "input_offset", "input_scale", "target_offset", "target_scale"), "normalization")
                if norm.get("fit_split") != "train":
                    raise ValueError("normalization must be fitted on train only")
                for key, size in (("input_offset", c), ("input_scale", c), ("target_offset", ct), ("target_scale", ct)):
                    values = np.asarray(norm.get(key, []), dtype=np.float64)
                    if values.shape != (size,) or not np.isfinite(values).all() or (key.endswith("scale") and not (values > 0).all()):
                        raise ValueError("normalization channel count or value invalid")
                provenance["normalization"] = norm
            if "groups" in ent:
                groups = json.loads((source.parent / ent["groups"]).read_text())
                if not isinstance(groups, list) or len(groups) != n or any(not isinstance(g, str) or not g.strip() for g in groups):
                    raise ValueError("groups require one nonempty string per record")
                provenance["groups"][split] = groups
            ids = json.loads((source.parent / ent["ids"]).read_text()) if "ids" in ent else [f"{split}_{j}" for j in range(n)]
            if (not isinstance(ids, list) or len(ids) != n or
                    any(not isinstance(v, str) or not v.strip() for v in ids) or len(set(ids)) != n):
                raise ValueError("grid ids must be unique nonempty strings, one per record")
            files = 0
            shard_digits = max(5, len(str((n - 1) // per_shard)))
            for start in range(0, n, per_shard):
                end = min(start+per_shard, n)
                meta = json.dumps(ids[start:end], ensure_ascii=True).encode()
                if len(meta) > 16 << 20:
                    raise ValueError("grid ID metadata exceeds limit")
                header = [20260930, 2 if vector_dim else 1, 1 if dtype == "float32" else 2, c, h, w, ct, end-start, len(meta), vector_dim] + [0]*246
                if paired:
                    header[0], header[1] = GRID_PAIR_MAGIC, GRID_PAIR_VERSION
                    header[11:16] = [*z.shape[1:], current.get("target_height", 0), current.get("target_width", 0)]
                elif target_masks:
                    header[0], header[1] = GRID_MASK_MAGIC, GRID_MASK_VERSION
                    header[GRID_MASK_HEADER_WORD] = mask_channels
                path = output / f"{split}_{files:0{shard_digits}d}.grid"
                fd, temporary = tempfile.mkstemp(dir=output, prefix=".grid-")
                try:
                    with os.fdopen(fd, "wb") as f:
                        f.write(struct.pack("<256I", *header))
                        f.write(meta)
                        for j in range(start, end):
                            if paired:
                                _write_pair(f, x, z, y, weights, j, ids[j])
                                continue
                            for array in (x[j],) if y is None else (x[j], y[j]):
                                if not np.isfinite(array).all():
                                    raise ValueError(f"nonfinite grid values at {split}[{j}]")
                                with np.errstate(over="ignore"):
                                    stored = array.astype("<f4" if dtype == "float32" else "<f2")
                                if not np.isfinite(stored).all():
                                    raise ValueError("float16 grid conversion overflow")
                                f.write(stored.tobytes(order="C"))
                            if mask is not None:
                                m = mask[j].reshape(-1)
                                if not ((m == 0) | (m == 1)).all():
                                    raise ValueError("grid masks must contain only 0 and 1")
                                planes = m.astype(np.uint8).reshape(mask_channels, h*w)
                                f.write(np.packbits(planes, axis=1, bitorder="little").tobytes())
                            if vectors is not None:
                                if not np.isfinite(vectors[j]).all():
                                    raise ValueError(f"nonfinite grid vector at record {ids[j]!r} ({split}[{j}])")
                                f.write(vectors[j].astype("<f4").tobytes(order="C"))
                    os.replace(temporary, path)
                    created.append(path)
                finally:
                    if os.path.exists(temporary):
                        os.unlink(temporary)
                files += 1
            pattern = f"{split}_" + "[0-9]" * shard_digits + ".grid"
            manifest["splits"][split] = {"pattern": pattern, "shards": files, "sequences": n, "tokens": 0}
        manifest["grid"] = geometry
        if geometry.get("vector_dim", 0):
            manifest["shard_format"] = "mixlab_grid_shard_v2"
        if target_masks:
            manifest["shard_format"] = GRID_MASK_FORMAT
        if paired:
            manifest["shard_format"] = f"mixlab_grid_shard_v{GRID_PAIR_VERSION}"
        if provenance["groups"] or "normalization" in provenance or "vectors" in provenance:
            manifest["grid_provenance"] = provenance
        path = output / "mixlab.dataset.json"
        fd, temporary = tempfile.mkstemp(dir=output, prefix=".manifest-")
        try:
            with os.fdopen(fd, "w") as f:
                f.write(json.dumps(manifest, indent=2) + "\n")
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    return manifest
