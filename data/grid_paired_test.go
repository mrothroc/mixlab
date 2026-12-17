package data

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func pairShardFixture() []byte {
	ids := []byte(`["pair17"]`)
	raw := make([]byte, 1024)
	for i, v := range []int{20261217, 4, 1, 1, 2, 3, 1, 1, len(ids), 0, 0, 2, 1, 2, 1, 2} {
		binary.LittleEndian.PutUint32(raw[4*i:], uint32(v))
	}
	raw = append(raw, ids...)
	for _, v := range []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 0, .25, .5} {
		raw = binary.LittleEndian.AppendUint32(raw, math.Float32bits(v))
	}
	return raw
}

func TestPairedGridPrefetchStorage(t *testing.T) {
	dir := t.TempDir()
	g := GridGeometry{Channels: 1, Height: 2, Width: 3, TargetChannels: 1, PairedChannels: 2, PairedHeight: 1, PairedWidth: 2, TargetHeight: 1, TargetWidth: 2}
	ds := &GridDataset{Geometry: g, DType: "float32", format: GridShardPairFormat}
	for j := range 5 {
		id := fmt.Sprintf("pair%02d", j)
		raw := pairShardFixture()
		copy(raw[1026:], id)
		path := filepath.Join(dir, id+".grid")
		if err := os.WriteFile(path, raw, 0600); err != nil {
			t.Fatal(err)
		}
		ds.paths = append(ds.paths, path)
		ds.records = append(ds.records, gridRecordRef{j, 0, id})
	}
	for _, depth := range []int{0, 2} {
		opts := GridPrefetchOptions{BatchSize: 2, Workers: 2, Depth: depth, Steps: 9}
		sampler, err := NewGridSampler(ds.Len(), 42)
		if err != nil {
			t.Fatal(err)
		}
		loader, err := NewGridPrefetch(ds, sampler, opts)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = loader.Close() }()
		buffers := map[*float32]bool{}
		var decoded, scratch int64
		for range opts.Steps {
			b, _, err := loader.Next()
			if err != nil {
				t.Fatal(err)
			}
			for _, v := range [][]float32{b.Inputs, b.PairedInputs, b.Targets, b.LossWeights} {
				if !buffers[&v[0]] {
					buffers[&v[0]] = true
					decoded += 4 * int64(cap(v))
				}
			}
		}
		<-loader.done
		for _, worker := range loader.reader.workers {
			scratch += int64(cap(worker.shard.scratch))
		}
		wantD, wantS := GridLoaderMemoryBounds(g, ds.DType, opts)
		if decoded != wantD || scratch != wantS {
			t.Fatalf("depth=%d payload=%d/%d scratch=%d/%d", depth, decoded, wantD, scratch, wantS)
		}
		t.Logf("depth=%d live decoded pool=%d scratch=%d bytes", depth, decoded, scratch)
	}
}

func TestPairedGridRecord(t *testing.T) {
	for _, tc := range []string{"ok", "magic", "dtype", "channels", "mask", "missing", "overflow", "vector", "reserved", "truncate", "negative", "nonbinary", "nan"} {
		t.Run(tc, func(t *testing.T) {
			raw := pairShardFixture()
			set := func(n int, v uint32) { binary.LittleEndian.PutUint32(raw[n*4:], v) }
			switch tc {
			case "magic":
				set(0, GridShardMagic)
			case "dtype":
				set(2, 2)
			case "channels":
				set(6, 2)
			case "mask":
				set(10, 1)
			case "missing":
				set(12, 0)
			case "overflow":
				set(13, math.MaxUint32)
			case "vector":
				set(9, 1)
			case "reserved":
				set(16, 1)
			case "truncate":
				raw = raw[:len(raw)-1]
			case "negative":
				binary.LittleEndian.PutUint32(raw[len(raw)-4:], math.Float32bits(-.25))
			case "nonbinary":
				binary.LittleEndian.PutUint32(raw[len(raw)-16:], math.Float32bits(.1))
			case "nan":
				binary.LittleEndian.PutUint32(raw[len(raw)-32:], math.Float32bits(float32(math.NaN())))
			}
			path := filepath.Join(t.TempDir(), "pair.grid")
			if err := os.WriteFile(path, raw, 0600); err != nil {
				t.Fatal(err)
			}
			s, err := OpenGridShard(path)
			if err != nil {
				if tc == "ok" || tc == "negative" || tc == "nonbinary" || tc == "nan" {
					t.Fatal(err)
				}
				return
			}
			defer func() { _ = s.Close() }()
			d := &GridDataset{Geometry: s.Geometry, DType: s.DType, format: "mixlab_grid_shard_v4", paths: []string{path}, records: []gridRecordRef{{0, 0, "pair17"}}}
			defer func() { _ = d.Close() }()
			b, err := d.ReadBatch([]int{0}, 2)
			if tc != "ok" {
				if err == nil || !strings.Contains(err.Error(), "pair17") {
					t.Fatal("expected record error", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(b.PairedInputs, []float32{7, 9, 8, 10, 0, 0, 0, 0}) || !slices.Equal(b.Targets, []float32{1, 0, 0, 0}) || !slices.Equal(b.LossWeights, []float32{.25, .5, 0, 0}) || len(b.LossMask) != 0 {
				t.Fatal(b)
			}
			decoded, scratch := GridLoaderMemoryBounds(s.Geometry, s.DType, GridPrefetchOptions{BatchSize: 2, Workers: 2, Depth: 2})
			actual := len(b.Inputs) + len(b.Targets) + len(b.PairedInputs) + len(b.LossWeights)
			if decoded != int64(3*actual*4) || scratch != int64(2*len(s.scratch)) {
				t.Fatal(decoded, scratch)
			}
			if _, err := NewGridBatch(s.Geometry, math.MaxInt); err == nil {
				t.Fatal("unbounded allocation")
			}
		})
	}
}
