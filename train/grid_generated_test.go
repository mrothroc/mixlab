package train

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/mrothroc/mixlab/data"
)

func generatedFixture(t *testing.T, dir string, workers int, extra ...string) TrainOptions {
	t.Helper()
	args := []string{"../examples/grid_generated.py", "setup", dir, "--workers", fmt.Sprint(workers)}
	out, err := exec.Command("python3", append(args, extra...)...).CombinedOutput()
	if err != nil {
		t.Fatalf("generated setup: %v %s", err, out)
	}
	return TrainOptions{GeneratedData: filepath.Join(dir, "generated.json"), GeneratorLauncher: filepath.Join(dir, "launcher.json")}
}

func matchingGenerated(t *testing.T, fit string, workers int) TrainOptions {
	t.Helper()
	return generatedFixture(t, filepath.Join(filepath.Dir(filepath.Dir(fit)), "src"), workers)
}

func TestGeneratedTrainingSource(t *testing.T) {
	fit, _ := prepareGridExample(t, "../examples/grid_matching_data.py")
	cfg, err := LoadArchConfig("../examples/grid_matching_tiny.json")
	if err != nil {
		t.Fatal(err)
	}
	opts := matchingGenerated(t, fit, 2)
	val, err := data.OpenGridDataset(fit, "val")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = val.Close() }()
	if _, err = openGridSource(cfg, fit, opts, nil); err == nil {
		t.Fatal("missing validation")
	}
	partial := opts
	partial.GeneratorLauncher = ""
	if _, err = openGridSource(cfg, fit, partial, val); err == nil {
		t.Fatal("implicit launcher")
	}
	cfg.Training.Seed = 587
	ds, err := openGridSource(cfg, fit, opts, val)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = ds.Close() }()
	if ds.seed != 42 || ds.Len() != 17 {
		t.Fatal("generated sampler used model seed or prepared length")
	}
	sampler, _ := data.NewGridSampler(ds.Len(), ds.seed)
	before := sampler.Snapshot()
	probe, e, err := ds.probe(t.Context(), cfg, sampler, 0)
	if err != nil || e != 0 || !reflect.DeepEqual(before, sampler.Snapshot()) {
		t.Fatal(e, err)
	}
	p, err := ds.stream(t.Context(), cfg, sampler, 0, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = p.Close() }()
	b, epoch, err := p.Next()
	if err != nil || epoch != 0 || !reflect.DeepEqual(b, probe) {
		t.Fatal("preflight differs", err)
	}
	for i, id := range b.IDs {
		out, err := exec.Command("python3", "../examples/grid_generated.py", "replay", opts.GeneratedData, id).CombinedOutput()
		var row struct {
			ID     string
			SHA256 string
		}
		h := sha256.New()
		for _, plane := range [][]float32{b.Inputs, b.PairedInputs, b.Targets, b.LossWeights} {
			width := len(plane) / b.BatchSize
			if e := binary.Write(h, binary.LittleEndian, plane[i*width:(i+1)*width]); e != nil {
				t.Fatal(e)
			}
		}
		if err != nil || json.Unmarshal(out, &row) != nil || row.ID != id || row.SHA256 != fmt.Sprintf("%x", h.Sum(nil)) {
			t.Fatal(id, string(out), err)
		}
	}
	// Only validation is pinned. A stale train shard must never be read.
	m, err := data.LoadDatasetManifest(fit)
	if err != nil {
		t.Fatal(err)
	}
	paths, _ := filepath.Glob(filepath.Join(filepath.Dir(fit), m.Splits["train"].Pattern))
	if len(paths) == 0 {
		t.Fatal("fixture has no train shards")
	}
	if err = os.Remove(paths[0]); err != nil {
		t.Fatal(err)
	}
	again, err := openGridSource(cfg, fit, opts, val)
	if err != nil || !reflect.DeepEqual(ds.identity(), again.identity()) {
		t.Fatal("prepared train data affected generated job", err)
	}
	name := filepath.Join(filepath.Dir(opts.GeneratedData), "train_paired_inputs.npy")
	if err = os.WriteFile(name, []byte("changed"), 0600); err != nil {
		t.Fatal(err)
	}
	changed, err := openGridSource(cfg, fit, opts, val)
	if err != nil {
		t.Fatal(err)
	}
	if err = changed.identity().Check(ds.identity()); err == nil || !strings.Contains(err.Error(), "contents") {
		t.Fatal(err)
	}
}
