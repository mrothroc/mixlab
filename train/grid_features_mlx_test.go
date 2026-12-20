//go:build mlx && cgo && (darwin || linux)

package train

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestGridFeaturesRecoverMatchingScores(t *testing.T) {
	if !runInStrictFP32Process(t) {
		return
	}
	if !mlxAvailable() {
		t.Skip("MLX required")
	}
	const config = "../examples/grid_matching_tiny.json"
	cfg, err := LoadArchConfig(config)
	if err != nil {
		t.Fatal(err)
	}
	fit, predict := prepareGridExample(t, "../examples/grid_matching_data.py")
	dir := t.TempDir()
	checkpoint := filepath.Join(dir, "model.safetensors")
	cfg.Training.Steps = 4
	if _, err := runGridTrain(cfg, fit, TrainOptions{SafetensorsPath: checkpoint}); err != nil {
		t.Fatal(err)
	}

	read := func(parts ...string) []byte {
		t.Helper()
		b, err := os.ReadFile(filepath.Join(parts...))
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	initial := read(checkpoint)
	run := func(out string, features ...string) string {
		t.Helper()
		base := filepath.Join(dir, out)
		err := RunPredictGrid(PredictGridOptions{ConfigPath: config, Input: predict, Output: base, SafetensorsLoad: checkpoint, Features: features})
		if err != nil {
			t.Fatal(err)
		}
		return base
	}
	plain := run("plain")
	names := []string{"net.zrelu1", "net.xrelu1", "net.response"}
	first, again := run("features", names...), run("again", names...)
	if !bytes.Equal(initial, read(checkpoint)) {
		t.Fatal("inference changed the checkpoint")
	}
	if entries, err := os.ReadDir(plain); err != nil || len(entries) != 6 {
		t.Fatalf("unexpected files with no features: %v, %v", entries, err)
	}
	var index struct{ Records []struct{ ID, File string } }
	raw := read(first, "predictions.json")
	if err := json.Unmarshal(raw, &index); err != nil || len(index.Records) != 5 || !bytes.Equal(raw, read(plain, "predictions.json")) {
		t.Fatalf("prediction record IDs/order or count changed: %s: %v", raw, err)
	}
	var manifest struct {
		Format, Layout string
		Features       []struct {
			Name, Directory string
			Shape           []int
		}
	}
	meta := read(first, "features.json")
	if err := json.Unmarshal(meta, &manifest); err != nil || manifest.Format != "mixlab.grid_features.v1" ||
		manifest.Layout != "CHW" || len(manifest.Features) != len(names) || !bytes.Equal(meta, read(again, "features.json")) {
		t.Fatalf("feature manifest: %s: %v", meta, err)
	}
	shapes := [][]int{{4, 5, 6}, {4, 11, 14}, {1, 7, 9}}
	for i, f := range manifest.Features {
		if f.Name != names[i] || !slices.Equal(f.Shape, shapes[i]) || f.Directory != fmt.Sprintf("features/%04d", i) {
			t.Fatalf("feature %d: %+v", i, f)
		}
		if files, err := os.ReadDir(filepath.Join(first, f.Directory)); err != nil || len(files) != len(index.Records) {
			t.Fatalf("feature %q has missing or padded records: %v, %v", f.Name, files, err)
		}
	}
	for row, rec := range index.Records {
		if !bytes.Equal(read(plain, rec.File), read(first, rec.File)) {
			t.Fatalf("prediction changed for %q", rec.ID)
		}
		maps := make([][]float32, len(names))
		for i, f := range manifest.Features {
			b := read(first, f.Directory, rec.File)
			y, err := decodeNPY(b)
			if err != nil || y.DType != "<f4" || !slices.Equal(y.Shape, f.Shape) || !bytes.Equal(b, read(again, f.Directory, rec.File)) {
				t.Fatalf("unstable or invalid map for %q %q: %v", rec.ID, f.Name, err)
			}
			// The same pair in different batches must not depend on neighbors.
			if row == 2 && !bytes.Equal(b, read(first, f.Directory, index.Records[0].File)) {
				t.Fatalf("feature %q changed with batch neighbors", f.Name)
			}
			maps[i] = y.F32
		}
		// Independent CHW cross-correlation, not the normalized logits.
		z, x, response := maps[0], maps[1], maps[2]
		for r := range 7 {
			for col := range 9 {
				var dot float64
				for k, v := range z {
					c, h, w := k/30, k/6%5, k%6
					dot += float64(v) * float64(x[(c*11+r+h)*14+col+w])
				}
				encoderNear(t, "candidate dot product", response[r*9+col], dot)
			}
		}
	}
}

func TestGridFeaturesSingleGrid(t *testing.T) {
	if !mlxAvailable() {
		t.Skip("MLX required")
	}
	const config = "../examples/grid_group_norm_tiny.json"
	cfg, err := LoadArchConfig(config)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	opts := PredictGridOptions{
		ConfigPath: config, Input: prepareTinyGrid(t), Output: filepath.Join(dir, "result"),
		SafetensorsLoad: filepath.Join(dir, "model.safetensors"),
		Features:        []string{"network.normalized", "network.activated"},
	}
	// A load failure after the readout directories were staged must leave
	// neither a partial result nor staging artifacts behind.
	if err := RunPredictGrid(opts); err == nil {
		t.Fatal("accepted a missing checkpoint")
	}
	if files, err := os.ReadDir(dir); err != nil || len(files) != 0 {
		t.Fatalf("failed prediction left files behind: %v, %v", files, err)
	}
	shapes, err := computeWeightShapes(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := exportSafetensors(opts.SafetensorsLoad, cfg, shapes, initWeightData(shapes, 4, "", 0)); err != nil {
		t.Fatal(err)
	}
	if err := RunPredictGrid(opts); err != nil {
		t.Fatal(err)
	}
	first := func(index int) []float32 {
		t.Helper()
		raw, err := os.ReadFile(filepath.Join(opts.Output, "features", fmt.Sprintf("%04d", index), "00000000.npy"))
		if err != nil {
			t.Fatal(err)
		}
		a, err := decodeNPY(raw)
		if err != nil || !slices.Equal(a.Shape, []int{4, 8, 8}) {
			t.Fatalf("unexpected feature shape: %v, %v", a.Shape, err)
		}
		return a.F32
	}
	norm, active := first(0), first(1)
	if slices.Min(norm) >= 0 || slices.Max(norm) <= 0 {
		t.Fatal("expected both positive and negative normalized values")
	}
	for i, v := range norm {
		if active[i] != max(0, v) {
			t.Fatalf("activation %d: got %g for normalized value %g", i, active[i], v)
		}
	}
}
