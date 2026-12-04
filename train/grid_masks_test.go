package train

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"github.com/mrothroc/mixlab/data"
	"github.com/mrothroc/mixlab/scripts"
)

func prepareTargetMaskGrid(t *testing.T, layout string) string {
	t.Helper()
	if err := exec.Command("python3", "-c", "import numpy").Run(); err != nil {
		t.Skip("numpy required for grid prepare integration")
	}
	dir := t.TempDir()
	writeNPYFloat32(t, filepath.Join(dir, "x.npy"), []int{1, 2, 2, 2}, make([]float32, 8))
	writeNPYFloat32(t, filepath.Join(dir, "y.npy"), []int{1, 2, 2, 2}, []float32{1, 100, 2, 100, 100, 3, 100, 4})
	writeNPYFloat32(t, filepath.Join(dir, "v.npy"), []int{1, 2}, []float32{.25, .75})
	mask := []float32{1, 0, 1, 0}
	planes := 1
	if layout != "shared" {
		planes = 2
		if layout == "repeated" {
			mask = append(mask, mask...)
		} else {
			mask = append(mask, 0, 1, 0, 1)
		}
	}
	writeNPYFloat32(t, filepath.Join(dir, "m.npy"), []int{1, planes, 2, 2}, mask)
	spec := map[string]any{"splits": map[string]any{
		"train": map[string]string{"inputs": "x.npy", "targets": "y.npy", "masks": "m.npy", "vectors": "v.npy"},
		"val":   map[string]string{"inputs": "x.npy", "targets": "y.npy", "masks": "m.npy", "vectors": "v.npy"},
	}}
	raw, err := json.Marshal(spec)
	if err != nil {
		t.Fatal(err)
	}
	source := filepath.Join(dir, "source.json")
	if err = os.WriteFile(source, raw, 0600); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "prepared")
	// Exercise the same embedded bundle shipped by the standalone binary.
	entry, err := prepareassets.Materialize(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("MIXLAB_SCRIPTS", filepath.Dir(entry))
	if err = runPrepare(PrepareOptions{Input: source, Output: out, InputFormat: "grid"}); err != nil {
		t.Fatal(err)
	}
	return filepath.Join(out, data.DatasetManifestFilename)
}

func targetMaskBatch(t *testing.T, manifest string) data.GridBatch {
	t.Helper()
	ds, err := data.OpenGridDataset(manifest, "train")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = ds.Close() }()
	b, err := ds.ReadBatch([]int{0}, 2)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestGridTargetMasksPrepareMetricsAndD4(t *testing.T) {
	b := targetMaskBatch(t, prepareTargetMaskGrid(t, "per_target"))
	if !slices.Equal(b.LossMask[:8], []float32{1, 0, 0, 1, 1, 0, 0, 1}) ||
		!slices.Equal(b.Targets[:8], []float32{1, 100, 100, 3, 2, 100, 100, 4}) ||
		!slices.Equal(b.Vectors, []float32{.25, .75, .25, .75}) {
		t.Fatal("prepare/decode layout", b)
	}
	for _, v := range b.LossMask[8:] {
		if v != 0 {
			t.Fatal("padded row participates in loss")
		}
	}
	check := func() {
		m := gridMetrics{}
		if err := m.add(b, make([]float32, len(b.Targets))); err != nil {
			t.Fatal(err)
		}
		if m.Count != 4 || m.MaskedMSE() != 7.5 || m.UnmaskedCount != 8 {
			t.Fatalf("metrics=%+v", m)
		}
	}
	check()
	seed := int64(0)
	for data.GridDihedralIndex(seed, 0, 0, b.IDs[0]) != 1 {
		seed++
	}
	a := data.GridAugmenter{}
	if err := a.Apply(b, seed, 0, 0); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(b.LossMask[:8], []float32{0, 1, 0, 1, 1, 0, 1, 0}) ||
		!slices.Equal(b.Targets[:8], []float32{100, 3, 100, 4, 1, 100, 2, 100}) {
		t.Fatal("90 degree rotation did not preserve target-specific validity", b)
	}
	check()
	for j, mask := range b.LossMask {
		if mask == 0 {
			b.Targets[j] = 1e30
		}
	}
	check()
}

func TestGridTargetMasksSharedEquivalence(t *testing.T) {
	shared := targetMaskBatch(t, prepareTargetMaskGrid(t, "shared"))
	repeated := targetMaskBatch(t, prepareTargetMaskGrid(t, "repeated"))
	if !reflect.DeepEqual(shared, repeated) {
		t.Fatal("legacy shared and v3 repeated masks differ")
	}
}

func TestGridTargetMasksPrefetchReplay(t *testing.T) {
	manifest := prepareTargetMaskGrid(t, "per_target")
	var reference []data.GridBatch
	for _, depth := range []int{0, 2} {
		ds, err := data.OpenGridDataset(manifest, "train")
		if err != nil {
			t.Fatal(err)
		}
		s, _ := data.NewGridSampler(ds.Len(), 19)
		// Restore at an epoch boundary, then compare augmentation and padding.
		_, _, _, _ = s.Next(2)
		state := s.Snapshot()
		restored, _ := data.NewGridSampler(ds.Len(), 19)
		if err = restored.Restore(state, 1, 2); err != nil {
			t.Fatal(err)
		}
		p, err := data.NewGridPrefetch(ds, restored, data.GridPrefetchOptions{BatchSize: 2, Depth: depth, Workers: 2, Steps: 3, Seed: 19, Dihedral: true})
		if err != nil {
			t.Fatal(err)
		}
		for step := 0; step < 3; step++ {
			b, _, err := p.Next()
			if err != nil {
				t.Fatal(err)
			}
			if depth == 0 {
				b.Inputs, b.Targets, b.LossMask, b.Vectors, b.IDs = slices.Clone(b.Inputs), slices.Clone(b.Targets), slices.Clone(b.LossMask), slices.Clone(b.Vectors), slices.Clone(b.IDs)
				reference = append(reference, b)
			} else if !reflect.DeepEqual(b, reference[step]) {
				t.Fatalf("prefetch changed replayed batch %d", step)
			}
		}
		if err = p.Close(); err != nil {
			t.Fatal(err)
		}
		_ = ds.Close()
	}
}
