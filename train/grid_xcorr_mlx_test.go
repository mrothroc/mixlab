//go:build mlx && cgo && (darwin || linux)

package train

import (
	"path/filepath"
	"slices"
	"testing"

	"github.com/mrothroc/mixlab/data"
)

func TestGridXCorrFullModelStep(t *testing.T) {
	// Both examples request strict FP32, a process-wide MLX policy.
	if !runInStrictFP32Process(t) {
		return
	}
	cfg, err := LoadArchConfig(gridMatchingConv5)
	if err != nil {
		t.Fatal(err)
	}
	exerciseReferenceGridStep(t, cfg)
}

func TestGridXCorrTrainingAndPrediction(t *testing.T) {
	if !runInStrictFP32Process(t) {
		return
	}
	if !mlxAvailable() {
		t.Skip("MLX required")
	}
	cfg, err := LoadArchConfig("../examples/grid_matching_tiny.json")
	if err != nil {
		t.Fatal(err)
	}
	fit, predict := prepareGridExample(t, "../examples/grid_matching_data.py")
	t.Setenv(gridMemoryPreflightEnv, "1")
	checkpoint := filepath.Join(t.TempDir(), "final.safetensors")
	// Include the shared encoder and the independent response statistics.
	checkReadOnly := func(cfg *ArchConfig, tr GPUTrainer, ds *data.GridDataset) (gridMetrics, error) {
		before, err := readTrainerWeights(tr)
		if err != nil {
			t.Fatal(err)
		}
		metrics, err := evaluateGridDataset(cfg, tr, ds)
		if err != nil {
			return metrics, err
		}
		after, err := readTrainerWeights(tr)
		if err != nil || !slices.EqualFunc(before, after, slices.Equal[[]float32]) {
			t.Fatalf("validation must preserve weights and running statistics: %v", err)
		}
		return metrics, nil
	}
	opts := TrainOptions{SafetensorsPath: checkpoint, ValEvery: 12}
	result, err := runGridTrainWithHooks(cfg, fit, opts, gridTrainHooks{evaluate: checkReadOnly})
	if err != nil {
		t.Fatal(err)
	}
	if !result.HasValLoss || !isFiniteLoss(result.LastValLoss) || !isFiniteLoss(result.FirstLoss) ||
		!(result.LastLoss > 0 && result.LastLoss < result.FirstLoss && result.LastValLoss < result.FirstLoss) {
		t.Fatal(result)
	}
	ds, err := data.OpenGridDataset(predict, "predict")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = ds.Close() }()
	const area = 7 * 9
	read := func() []float32 {
		t.Helper()
		var all []float32
		err := visitGridPredictions(cfg, checkpoint, ds, func(b data.GridBatch, logits []float32) error {
			if len(logits) != area*cfg.Training.BatchSize {
				t.Fatal(len(logits))
			}
			all = append(all, logits[:b.Count*area]...)
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
		return all
	}
	first := read()
	want := [][2]int{{1, 5}, {0, 0}, {1, 5}, {6, 8}, {4, 3}}
	if len(first) != len(want)*area || !slices.Equal(first, read()) {
		t.Fatal("expected stable maps after native checkpoint reload")
	}
	// Rows 0 and 2 are the same pair with different batch neighbors.
	if !slices.Equal(first[:area], first[2*area:3*area]) {
		t.Fatal("neighbor pair changed prediction")
	}
	for i, pos := range want {
		row := first[i*area : (i+1)*area]
		k := slices.Index(row, slices.Max(row))
		if k/9 != pos[0] || k%9 != pos[1] {
			t.Fatalf("pair %d: response peak (%d,%d), want %v", i, k/9, k%9, pos)
		}
	}
	cfg.Training.BatchSize = 1
	single := read()
	if len(single) != len(first) {
		t.Fatalf("single-row predictions: got %d logits, want %d", len(single), len(first))
	}
	for i, v := range single {
		encoderNear(t, "single-row score", v, float64(first[i]))
	}
}
