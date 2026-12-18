//go:build mlx && cgo && (darwin || linux)

package train

import (
	"math"
	"path/filepath"
	"reflect"
	"testing"
)

func TestGridSGDReplayAcrossEpoch(t *testing.T) {
	// The recipe requests strict FP32, a process-wide MLX policy.
	if !runInStrictFP32Process(t) {
		return
	}
	if !mlxAvailable() {
		t.Skip("MLX required")
	}
	fit, _ := prepareGridExample(t, "../examples/grid_matching_data.py")
	cfg := matchingRecipe(t, "--tiny", "--manifest", fit, "--epochs", "2")
	if cfg.Training.Steps != 18 {
		t.Fatal(cfg.Training.Steps)
	}
	t.Setenv(gridMemoryPreflightEnv, "1")
	run := func(resume string) (resumeManifest, resumeLoadedState) {
		t.Helper()
		dir := t.TempDir()
		start := 0
		if resume != "" {
			start = 9
		}
		fn := func(tr GPUTrainer, b objectiveBatch, bs int, lr float32) (float32, error) {
			want := .01 * math.Pow(10, -2*float64(start/9)/49)
			if math.Abs(float64(lr)-want) > 1e-9 || (b.grid.Count == 1) != (start%9 == 8) {
				t.Fatalf("update %d lr %g want %g batch %d", start, lr, want, b.grid.Count)
			}
			start++
			if err := submitPreparedStepGPU(tr, b, bs, 0, lr); err != nil {
				return 0, err
			}
			return tr.CollectLossGPU()
		}
		res, err := runGridTrainWithStep(cfg, fit, TrainOptions{Resume: resume, CheckpointDir: dir, CheckpointEvery: 9, ValEvery: 9}, fn)
		if err != nil || !res.HasValLoss || !isFiniteLoss(res.LastValLoss) || start != 18 {
			t.Fatal(res, err)
		}
		m, err := resolveResumeManifest(dir)
		if err != nil {
			t.Fatal(err)
		}
		s, err := loadResumeState(m)
		if err != nil {
			t.Fatal(err)
		}
		return m, s
	}
	a, one := run("")
	b, two := run(filepath.Join(filepath.Dir(a.ManifestPath), resumeManifestFilename(9)))
	if a.Optimizer.CommittedSteps != 18 || len(one.Trainer.Tensors) != 6 || !reflect.DeepEqual(a.Grid, b.Grid) ||
		!reflect.DeepEqual(a.Schedule, b.Schedule) || !reflect.DeepEqual(one.Trainer, two.Trainer) {
		t.Fatal("resume changed sampler, metrics, schedule or momentum")
	}
	left, err := torchStateFileHash(one.ModelPath)
	if err != nil {
		t.Fatal(err)
	}
	right, err := torchStateFileHash(two.ModelPath)
	if err != nil || left != right {
		t.Fatal(left, right, err)
	}
}
