import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
from prepare_grid import prepare_grid


class PairedGridTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.spec = {
            "layout": "NHWC",
            "records_per_shard": 1,
            "splits": {
                "train": {
                    k: k + ".npy"
                    for k in ("inputs", "paired_inputs", "targets", "loss_weights")
                }
            },
        }
        self.x = np.arange(48, dtype=np.float32).reshape(2, 3, 4, 2)
        self.z = self.x[:, :2, :3, :] + 100
        self.y = (self.z[..., :1] > 110).astype(np.float32)
        self.w = np.full_like(self.y, 0.125)
        self.arrays = {
            "inputs": self.x,
            "paired_inputs": self.z,
            "targets": self.y,
            "loss_weights": self.w,
        }

    def prepare(self):
        for name, a in self.arrays.items():
            np.save(self.root / (name + ".npy"), a)
        path = self.root / "source.json"
        path.write_text(json.dumps(self.spec))
        return prepare_grid(path, self.root / "out")

    def test_bytes(self):
        m = self.prepare()
        self.assertEqual(m["shard_format"], "mixlab_grid_shard_v4")
        self.assertEqual(m["splits"]["train"]["shards"], 2)
        raw = (self.root / "out/train_00001.grid").read_bytes()
        words = struct.unpack("<256I", raw[:1024])
        self.assertEqual(words[:8], (20261217, 4, 1, 2, 3, 4, 1, 1))
        self.assertEqual(words[9:16], (0, 0, 2, 2, 3, 2, 3))
        self.assertEqual(json.loads(raw[1024 : 1024 + words[8]]), ["train_1"])
        self.assertEqual(
            raw[1024 + words[8] :],
            b"".join(
                a[1].transpose(2, 0, 1).astype("<f4").tobytes()
                for a in (self.x, self.z, self.y, self.w)
            ),
        )

    def test_predict_chw(self):
        self.spec = {
            "splits": {
                "predict": {
                    "inputs": "inputs.npy",
                    "paired_inputs": "paired_inputs.npy",
                }
            }
        }
        self.arrays = {k: a.transpose(0, 3, 1, 2) for k, a in self.arrays.items()}
        g = self.prepare()["grid"]
        self.assertEqual(
            (g["height"], g["paired_height"], g["target_channels"]), (3, 2, 0)
        )

    def test_bad_values_cleanup(self):
        for k, value in (
            ("inputs", np.nan),
            ("paired_inputs", np.inf),
            ("targets", 0.5),
            ("loss_weights", -1),
            ("loss_weights", np.nan),
        ):
            with self.subTest(k=k, value=value):
                a = self.arrays[k]
                old = a[1, 0, 0, 0]
                a[1, 0, 0, 0] = value
                with self.assertRaisesRegex(ValueError, "train_1"):
                    self.prepare()
                self.assertFalse(list((self.root / "out").iterdir()))
                a[1, 0, 0, 0] = old

    def test_rejections(self):
        split = self.spec["splits"]["train"]
        for key in ("paired_inputs", "targets", "loss_weights"):
            v = split.pop(key)
            with self.assertRaises(ValueError):
                self.prepare()
            split[key] = v
        for key in ("vectors", "masks"):
            split[key] = "targets.npy"
            with self.assertRaises(ValueError):
                self.prepare()
            del split[key]
        for key in ("paired_inputs", "targets", "loss_weights"):
            orig = self.arrays[key]
            self.arrays[key] = orig[:1]
            with self.assertRaises(ValueError):
                self.prepare()
            self.arrays[key] = orig
        self.spec["layout"] = "guess"
        with self.assertRaises(ValueError):
            self.prepare()
