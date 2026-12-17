//go:build mlx && cgo && (darwin || linux)

package train

import (
	"math"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"

	"github.com/mrothroc/mixlab/arch"
	"github.com/mrothroc/mixlab/data"
	"github.com/mrothroc/mixlab/gpu"
)

// One trainable scalar per response lets the native backward be checked at
// every pixel, independent of a convolution's reduction over shared weights.
func TestPairedGridNativeGradients(t *testing.T) {
	if !mlxAvailable() {
		t.Skip("MLX required")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	cfg, err := arch.ParseArchConfig([]byte(`{
 "input_adapter":{"kind":"grid","channels":1,"height":2,"width":3,"paired_grid":{"channels":1,"height":2,"width":3}},
 "dense_regression":{"output":"net.y","target_channels":1,"loss":"weighted_bce_logits"},
 "blocks":[{"type":"custom","name":"net","weights":[{"name":"w","shape":["B","IH","IW","C"]}],"ops":[
 {"op":"add","inputs":["x","z"],"output":"pair"},
 {"op":"add","inputs":["pair","w"],"output":"y"}]}],
 "training":{"objective":"dense_regression","batch_size":2,"steps":5,"optimizer":"adamw"}
 }`), "bce")
	if err != nil {
		t.Fatal(err)
	}
	p, err := arch.BuildGridIRProgram(cfg, true)
	if err != nil {
		t.Fatal(err)
	}
	g, err := modelGridGeometry(cfg)
	if err != nil {
		t.Fatal(err)
	}
	b, err := data.NewGridBatch(g, 2)
	if err != nil {
		t.Fatal(err)
	}
	logits := []float32{-1000, 1000, 0, 0, 1.25, -4, 1000, -1000, 3, 1, 0, 0}
	copy(b.Targets, []float32{1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0})
	tr, err := initGPUTrainer(p, cfg, [][]float32{logits}, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer tr.CloseTrainer()
	h := tr.(*mlxGPUTrainer).handle
	for _, tc := range []struct {
		count int
		scale float32
	}{{2, 1}, {2, 2}, {1, 1}, {1, 0}} {
		b.Count = tc.count
		for j, w := range []float32{.125, .25, .5, .25, 2, 0, 0, 0, 0, 0, 0, 0} {
			b.LossWeights[j] = w * tc.scale
		}
		inputs, err := makeGridInputs(p.Inputs, &b)
		if err != nil {
			t.Fatal(err)
		}
		loss, err := gpu.TrainerEvaluate(h, inputs)
		if err != nil {
			t.Fatal(err)
		}
		var oracle gridMetrics
		if err = oracle.add(b, logits); err != nil {
			t.Fatal(err)
		}
		if !isFiniteLoss(float64(loss)) || math.Abs(float64(loss)-oracle.Loss()) > 1e-4 {
			t.Fatalf("%+v: loss=%g want %g", tc, loss, oracle.Loss())
		}
		if _, err = gpu.TrainerComputeMeanSquareGrads(h, inputs, "loss"); err != nil {
			t.Fatal(err)
		}
		grad := make([]float32, len(logits))
		if err = gpu.TrainerReadGrad(h, 0, grad); err != nil {
			t.Fatal(err)
		}
		for j, v := range grad {
			// The diagnostic differentiates loss squared.
			if loss != 0 {
				v /= 2 * loss
			}
			want := (1/(1+math.Exp(-float64(logits[j]))) - float64(b.Targets[j])) * float64(b.LossWeights[j]) / float64(tc.count)
			if !isFiniteLoss(float64(v)) || math.Abs(float64(v)-want) > 1e-6 {
				t.Fatalf("%+v: grad[%d]=%g want %g", tc, j, v, want)
			}
		}
	}
}

func TestPairedGridTrainingResumePredict(t *testing.T) {
	testPairedGridReplay(t, pairedExample)
}

const encoderExample = "../examples/grid_paired_encoder_tiny.json"

func TestGridEncoderTrainingResumePredict(t *testing.T) {
	testPairedGridReplay(t, encoderExample)
}

func testPairedGridReplay(t *testing.T, file string) {
	t.Helper()
	if !mlxAvailable() {
		t.Skip("MLX required")
	}
	fit, predict := preparePairedExample(t)
	cfg, err := LoadArchConfig(file)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	fullDir, resumeDir := filepath.Join(dir, "full"), filepath.Join(dir, "resumed")
	opts := TrainOptions{CheckpointDir: fullDir, CheckpointEvery: 2, ValEvery: 6}
	t.Setenv(gridMemoryPreflightEnv, "1")
	firstEval := -1
	full, err := runGridTrainWithHooks(cfg, fit, opts, gridTrainHooks{evaluate: func(cfg *ArchConfig, tr GPUTrainer, d *data.GridDataset) (gridMetrics, error) {
		if firstEval < 0 {
			stats, e := readOptimizerStats(tr)
			if e != nil {
				return gridMetrics{}, e
			}
			firstEval = int(stats.CommittedSteps)
		}
		return evaluateGridDataset(cfg, tr, d)
	}})
	if err != nil {
		t.Fatal(err)
	}
	if file == encoderExample && firstEval != 1 || file == pairedExample && firstEval != 0 {
		t.Fatal("first validation after", firstEval, "updates")
	}
	if !full.HasValLoss || math.Abs(full.FirstLoss-math.Ln2) > 1e-5 || !(full.LastValLoss > 0 && full.LastValLoss < math.Ln2 && full.LastLoss < full.FirstLoss) {
		t.Fatal(full)
	}
	best := filepath.Join(fullDir, "best.safetensors")
	var meta map[string]string
	if _, err = loadSafetensorsWithMetadata(best, &meta); err != nil {
		t.Fatal(err)
	}
	if meta["grid_best_weighted_bce_logits"] == "" || meta["grid_best_masked_rmse"] != "" || meta["paired_grid_layout"] == "" {
		t.Fatal(meta)
	}
	if err = runGridEval(cfg, fit, best); err != nil {
		t.Fatal(err)
	}
	zero := 0
	cfg.Training.GridLoader = &arch.GridLoaderSpec{PrefetchBatches: &zero, ReadWorkers: 1}
	opts.Resume = filepath.Join(fullDir, resumeManifestFilename(2))
	opts.CheckpointDir = resumeDir
	resumed, err := runGridTrain(cfg, fit, opts)
	if err != nil || resumed.LastLoss != full.LastLoss || resumed.LastValLoss != full.LastValLoss {
		t.Fatal(full, resumed, err)
	}
	a, err := resolveResumeManifest(fullDir)
	if err != nil {
		t.Fatal(err)
	}
	b, err := resolveResumeManifest(resumeDir)
	if err != nil {
		t.Fatal(err)
	}
	sa, err := loadResumeState(a)
	if err != nil {
		t.Fatal(err)
	}
	sb, err := loadResumeState(b)
	if err != nil || !reflect.DeepEqual(sa.Trainer, sb.Trainer) || !reflect.DeepEqual(a.Grid, b.Grid) || a.Grid.BestRMSE != nil {
		t.Fatal("optimizer/sampler replay mismatch", err)
	}
	shapes, err := computeWeightShapes(cfg)
	if err != nil {
		t.Fatal(err)
	}
	wa, _, err := loadGridWeights(sa.ModelPath, cfg, shapes, nil)
	if err != nil {
		t.Fatal(err)
	}
	wb, _, err := loadGridWeights(sb.ModelPath, cfg, shapes, nil)
	if err != nil || !reflect.DeepEqual(wa, wb) {
		t.Fatal("model replay mismatch", err)
	}
	if file == encoderExample {
		if len(wa) != 7 || len(sa.Trainer.Tensors) != 10 {
			t.Fatal("unexpected model or optimizer count", len(wa), len(sa.Trainer.Tensors))
		}
		seen := map[[2]int]bool{}
		for _, s := range sa.Trainer.Tensors {
			id := [2]int{s.WeightIndex, int(s.Kind)}
			if shapes[s.WeightIndex].IsBuffer || seen[id] {
				t.Fatal("buffer or duplicate optimizer slot", id)
			}
			seen[id] = true
		}
		if wa[5][0] <= 0 || wa[5][1] <= 0 {
			t.Fatal("missing running sigma", wa[5])
		}
	}
	cfg.InputAdapter.Height++
	if _, _, err = loadGridWeights(best, cfg, shapes, nil); err == nil || !strings.Contains(err.Error(), "layout") {
		t.Fatal("changed layout", err)
	}
	for _, name := range []string{"a", "b"} {
		if err = RunPredictGrid(PredictGridOptions{ConfigPath: file, SafetensorsLoad: best, Input: predict, Output: filepath.Join(dir, name)}); err != nil {
			t.Fatal(err)
		}
	}
	const verify = `
from pathlib import Path
import numpy as np, sys, json
a,b=[Path(sys.argv[1])/name for name in ('a','b')]
meta=json.loads((a/'predictions.json').read_text())
assert [r['id'] for r in meta['records']]==['predict_0','predict_1','predict_2']
pred=[]
for row in meta['records']:
    f=row['file']
    y=np.load(a/f)
    assert y.shape==(1,2,3) and np.isfinite(y).all()
    np.testing.assert_array_equal(y,np.load(b/f))
    pred.append(y)
for i in [1,2]:
    assert np.flatnonzero(abs(pred[i]-pred[0])>1e-5).tolist()==[i-1]
`
	if out, err := exec.Command("python3", "-c", verify, dir).CombinedOutput(); err != nil {
		t.Fatalf("%s: %v", out, err)
	}
}

func TestPairedGridValidationTarget(t *testing.T) {
	if !mlxAvailable() {
		t.Skip("MLX required")
	}
	fit, _ := preparePairedExample(t)
	cfg := pairedExampleConfig(t)
	// log(2) < .75 < sqrt(log(2)). The initial BCE should stop training.
	cfg.Training.TargetValLoss = .75
	t.Setenv(gridMemoryPreflightEnv, "0")
	result, err := runGridTrainWithStep(cfg, fit, TrainOptions{}, func(GPUTrainer, objectiveBatch, int, float32) (float32, error) {
		t.Fatal("initial validation should have stopped before optimizer step")
		return 0, nil
	})
	if err != nil || !result.HasValLoss || math.Abs(result.LastValLoss-math.Ln2) > 1e-6 {
		t.Fatal(result, err)
	}
}
