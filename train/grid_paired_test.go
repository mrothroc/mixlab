package train

import (
	"math"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/mrothroc/mixlab/arch"
	"github.com/mrothroc/mixlab/data"
	"github.com/mrothroc/mixlab/scripts"
)

const pairedExample = "../examples/grid_paired_tiny.json"

func pairedExampleConfig(t *testing.T) *ArchConfig {
	t.Helper()
	cfg, err := LoadArchConfig(pairedExample)
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

func preparePairedExample(t *testing.T) (string, string) {
	t.Helper()
	return prepareGridExample(t, "../examples/grid_paired_data.py")
}

func prepareGridExample(t *testing.T, generator string) (string, string) {
	t.Helper()
	if err := exec.Command("python3", "-c", "import numpy").Run(); err != nil {
		t.Skip("numpy required for grid prepare integration")
	}
	dir := t.TempDir()
	src := filepath.Join(dir, "src")
	if out, err := exec.Command("python3", generator, src).CombinedOutput(); err != nil {
		t.Fatalf("%s: %v", out, err)
	}
	entry, err := prepareassets.Materialize(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("MIXLAB_SCRIPTS", filepath.Dir(entry))
	prepare := func(name string) string {
		out := filepath.Join(dir, name)
		if err := runPrepare(PrepareOptions{Input: filepath.Join(src, name+".json"), Output: out, InputFormat: "grid"}); err != nil {
			t.Fatal(err)
		}
		return filepath.Join(out, data.DatasetManifestFilename)
	}
	return prepare("fit"), prepare("predict")
}

func TestPairedGridExampleReplay(t *testing.T) {
	cfg := pairedExampleConfig(t)
	fit, predict := preparePairedExample(t)
	ds, err := data.OpenGridDataset(fit, "train")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = ds.Close() }()
	if ds.Len() != 5 {
		t.Fatal(ds.Len())
	}
	g := ds.Geometry
	if err = checkGridGeometry(cfg, g, true); err != nil {
		t.Fatal(err)
	}
	for _, edit := range []func(*data.GridGeometry){
		func(g *data.GridGeometry) { g.PairedWidth++ },
		func(g *data.GridGeometry) { g.TargetWidth++ },
		func(g *data.GridGeometry) { g.TargetHeight++ },
		func(g *data.GridGeometry) { g.PairedChannels = 0 },
	} {
		bad := g
		edit(&bad)
		if checkGridGeometry(cfg, bad, true) == nil {
			t.Fatal("accepted wrong geometry", bad)
		}
	}
	p, err := arch.BuildGridIRProgram(cfg, true)
	if err != nil {
		t.Fatal(err)
	}
	sampler := func() *data.GridSampler {
		s, e := data.NewGridSampler(ds.Len(), 42)
		if e != nil {
			t.Fatal(e)
		}
		return s
	}
	for _, depth := range []int{0, 2} {
		oracle, s := sampler(), sampler()
		for range 2 {
			if _, _, _, err = oracle.Next(2); err != nil {
				t.Fatal(err)
			}
		}
		if err = s.Restore(oracle.Snapshot(), 2, 2); err != nil {
			t.Fatal(err)
		}
		loader, err := data.NewGridPrefetch(ds, s, data.GridPrefetchOptions{BatchSize: 2, Workers: 2, Depth: depth, Steps: 5})
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = loader.Close() }()
		for step := range 5 {
			ids, epoch, _, _ := oracle.Next(2)
			want, err := ds.ReadBatch(ids, 2)
			if err != nil {
				t.Fatal(err)
			}
			b, gotEpoch, err := loader.Next()
			if err != nil || gotEpoch != epoch || !reflect.DeepEqual(want, b) {
				t.Fatalf("depth=%d step=%d: %v; got %+v want %+v", depth, step, err, b, want)
			}
			if step == 0 && b.Count != 1 {
				t.Fatal("did not resume on partial batch")
			}
			for j, w := range b.LossWeights {
				row, k := j/6, j%6
				if row >= b.Count {
					if w != 0 || b.Targets[j] != 0 || b.PairedInputs[j] != 0 {
						t.Fatal("nonzero padding")
					}
					continue
				}
				x := b.Inputs[row*20+(1+k/3)*5+1+k%3]
				if (x+b.PairedInputs[j] > 0) != (b.Targets[j] == 1) || (k == 5 && w != 0) || (k != 5 && w != 0.2) {
					t.Fatal("misaligned pair", b)
				}
			}
			if _, err = makeGridInputs(p.Inputs, &b); err != nil {
				t.Fatal(err)
			}
		}
	}
	unlabeled, err := data.OpenGridDataset(predict, "predict")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = unlabeled.Close() }()
	if checkGridGeometry(cfg, unlabeled.Geometry, false) != nil || checkGridGeometry(cfg, unlabeled.Geometry, true) == nil {
		t.Fatal("label-free contract")
	}
}

func TestPairedGridMetrics(t *testing.T) {
	g := data.GridGeometry{Channels: 1, Height: 1, Width: 3, PairedChannels: 1, PairedHeight: 1, PairedWidth: 2, TargetHeight: 1, TargetWidth: 2, TargetChannels: 1}
	for _, size := range []int{1, 2, 3} {
		b, err := data.NewGridBatch(g, size)
		if err != nil {
			t.Fatal(err)
		}
		weights := []float32{.25, .5, 0, 0, 2, 0}
		labels := []float32{1, 0, 0, 0, 1, 1}
		logits := []float32{0, 1000, 0, 0, -1, 1000}
		var m gridMetrics
		for i := 0; i < 3; i += size {
			b.Count = min(size, 3-i)
			clear(b.LossWeights)
			copy(b.LossWeights, weights[2*i:])
			copy(b.Targets, labels[2*i:])
			pred := make([]float32, len(b.Targets))
			copy(pred, logits[2*i:])
			if err = m.add(b, pred); err != nil {
				t.Fatal(err)
			}
		}
		want := (.25*math.Ln2 + 500 + 2*math.Log1p(math.E)) / 3
		if math.Abs(m.Loss()-want) > 1e-10 || m.SelectionScore() != m.Loss() || !strings.Contains(m.String(1), "weighted_bce_logits=") || m.Count != 3 {
			t.Fatal(m, want)
		}
		clear(b.LossWeights)
		if err = checkGridTrainingBatch(b); err == nil {
			t.Fatal("accepted unsupervised update")
		}
		var empty gridMetrics
		if err = empty.add(b, b.Targets); err != nil || empty.Count != 0 || empty.Loss() != 0 {
			t.Fatal(empty, err)
		}
	}
	legacy := gridMetrics{SSE: 18, Count: 2}
	if legacy.Loss() != 9 || legacy.SelectionScore() != 3 {
		t.Fatal(legacy)
	}
}

func TestPairedGridRejectTorchExport(t *testing.T) {
	err := RunExportTorchState(ExportTorchStateOptions{ConfigPath: pairedExample, SafetensorsLoad: "unused", MapPath: "unused", OutputDir: t.TempDir()})
	if err == nil || !strings.Contains(err.Error(), "paired_grid") {
		t.Fatal(err)
	}
}
