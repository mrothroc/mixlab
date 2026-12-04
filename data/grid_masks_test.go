package data

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func gridTargetMaskFixture(planes, vectors int) []byte {
	ids := []byte(`["pair"]`)
	b := make([]byte, 1024)
	for j, n := range []int{20261204, 3, 1, 1, 1, 3, 2, 1, len(ids), vectors, planes} {
		binary.LittleEndian.PutUint32(b[4*j:], uint32(n))
	}
	b = append(b, ids...)
	for _, v := range []float32{1, 2, 3, 10, 20, 30, 40, 50, 60} {
		b = binary.LittleEndian.AppendUint32(b, math.Float32bits(v))
	}
	b = append(b, []byte{5, 2}[:planes]...)
	for j := 0; j < vectors; j++ {
		b = binary.LittleEndian.AppendUint32(b, math.Float32bits(float32(j)+.125))
	}
	return b
}

func TestGridTargetMaskShard(t *testing.T) {
	for _, planes := range []int{1, 2} {
		for _, vectors := range []int{0, 2} {
			path := filepath.Join(t.TempDir(), "record.grid")
			if err := os.WriteFile(path, gridTargetMaskFixture(planes, vectors), 0600); err != nil {
				t.Fatal(err)
			}
			s, err := OpenGridShard(path)
			if err != nil {
				t.Fatal(err)
			}
			x, y, mask, v := make([]float32, 3), make([]float32, 6), make([]float32, 6), make([]float32, vectors)
			err = s.ReadNHWCWithVectors(0, x, y, mask, v)
			_ = s.Close()
			if err != nil {
				t.Fatal(err)
			}
			want := []float32{1, 0, 0, 1, 1, 0}
			if planes == 1 {
				want = []float32{1, 1, 0, 0, 1, 1}
			}
			if !slices.Equal(mask, want) || !slices.Equal(y, []float32{10, 40, 20, 50, 30, 60}) {
				t.Fatal(mask, y)
			}
			for j, value := range v {
				if value != float32(j)+.125 {
					t.Fatal(v)
				}
			}
		}
	}
}

func TestGridTargetMaskCorruption(t *testing.T) {
	for _, kind := range []string{"zero", "wrong_count", "reserved", "truncated", "trailing", "padding_first", "padding_second", "legacy_magic", "legacy_version"} {
		t.Run(kind, func(t *testing.T) {
			b := gridTargetMaskFixture(2, 2)
			switch kind {
			case "zero":
				binary.LittleEndian.PutUint32(b[40:], 0)
			case "wrong_count":
				binary.LittleEndian.PutUint32(b[40:], 3)
			case "reserved":
				b[44] = 1
			case "truncated":
				b = b[:len(b)-1]
			case "trailing":
				b = append(b, 0)
			case "padding_first":
				b[len(b)-10] |= 128
			case "padding_second":
				b[len(b)-9] |= 128
			case "legacy_magic":
				binary.LittleEndian.PutUint32(b, GridShardMagic)
			case "legacy_version":
				binary.LittleEndian.PutUint32(b[4:], 2)
			}
			path := filepath.Join(t.TempDir(), "bad.grid")
			if err := os.WriteFile(path, b, 0600); err != nil {
				t.Fatal(err)
			}
			s, err := OpenGridShard(path)
			if err == nil {
				err = s.ReadNHWCWithVectors(0, make([]float32, 3), make([]float32, 6), make([]float32, 6), make([]float32, 2))
				_ = s.Close()
			}
			if err == nil {
				t.Fatal("corrupt mask layout accepted")
			}
		})
	}
}

func TestGridTargetMaskDatasetIdentity(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "train.grid")
	raw := gridTargetMaskFixture(2, 2)
	if err := os.WriteFile(path, raw, 0600); err != nil {
		t.Fatal(err)
	}
	m := DatasetManifest{Format: "mixlab.dataset", Version: 1, Representation: "grid", Modality: "image", FeatureDType: "float32", ShardFormat: "mixlab_grid_shard_v3", Grid: &GridGeometry{Channels: 1, Height: 1, Width: 3, TargetChannels: 2, VectorDim: 2}, Task: &DatasetTask{Type: "dense_regression"}, Splits: map[string]DatasetSplit{"train": {Pattern: "train.grid", Shards: 1, Sequences: 1}}}
	m.GridProvenance = &GridProvenance{Vectors: map[string]GridVectorSource{"train": {Name: "v.npy", Width: 2, SHA256: strings.Repeat("0", 64)}}}
	encoded, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	manifest := filepath.Join(dir, DatasetManifestFilename)
	if err = os.WriteFile(manifest, encoded, 0600); err != nil {
		t.Fatal(err)
	}
	d, err := OpenGridDataset(manifest, "train")
	if err != nil {
		t.Fatal(err)
	}
	_ = d.Close()
	before, err := GridDatasetIdentity(manifest)
	if err != nil {
		t.Fatal(err)
	}
	raw[len(raw)-10] ^= 1
	if err = os.WriteFile(path, raw, 0600); err != nil {
		t.Fatal(err)
	}
	after, err := GridDatasetIdentity(manifest)
	if err != nil || before == after {
		t.Fatal("mask not bound to identity", err)
	}
	m.ShardFormat = GridShardVectorFormat
	encoded, err = json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(manifest, encoded, 0600); err != nil {
		t.Fatal(err)
	}
	if d, err = OpenGridDataset(manifest, "train"); err == nil {
		_ = d.Close()
		t.Fatal("manifest accepted a shard of another version")
	}
}

func TestGridTargetMaskMemoryBound(t *testing.T) {
	g := GridGeometry{Channels: 1, Height: 3, Width: 3, TargetChannels: 2, VectorDim: 2}
	_, scratch := GridLoaderMemoryBounds(g, "float32", GridPrefetchOptions{BatchSize: 2, Workers: 2})
	want := int64(2 * (9*3*4 + 2*2 + 2*4))
	if scratch != want {
		t.Fatalf("scratch=%d want=%d including two separately packed mask planes", scratch, want)
	}
}

func TestGridTargetMaskInputOnlyShard(t *testing.T) {
	raw := gridTargetMaskFixture(2, 0)
	binary.LittleEndian.PutUint32(raw[24:], 0) // No target channels.
	binary.LittleEndian.PutUint32(raw[40:], 0) // No mask planes.
	start := 1024 + int(binary.LittleEndian.Uint32(raw[32:]))
	raw = raw[:start+3*4]
	path := filepath.Join(t.TempDir(), "inputs.grid")
	if err := os.WriteFile(path, raw, 0600); err != nil {
		t.Fatal(err)
	}
	s, err := OpenGridShard(path)
	if err != nil {
		t.Fatal(err)
	}
	x := make([]float32, 3)
	err = s.ReadNHWC(0, x, nil, nil)
	_ = s.Close()
	if err != nil || !slices.Equal(x, []float32{1, 2, 3}) {
		t.Fatal(x, err)
	}
	binary.LittleEndian.PutUint32(raw[40:], 1)
	if err = os.WriteFile(path, raw, 0600); err != nil {
		t.Fatal(err)
	}
	if s, err = OpenGridShard(path); err == nil {
		_ = s.Close()
		t.Fatal("target-free shard accepted mask planes")
	}
}
