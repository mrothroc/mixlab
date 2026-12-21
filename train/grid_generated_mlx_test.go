//go:build mlx && cgo && (darwin || linux)

package train

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/mrothroc/mixlab/arch"
	"github.com/mrothroc/mixlab/data"
	"github.com/mrothroc/mixlab/gpu"
)

func TestGeneratedGridSGD(t *testing.T) {
	if !runInStrictFP32Process(t) {
		return
	}
	if !mlxAvailable() {
		t.Skip("MLX required")
	}
	fit, _ := prepareGridExample(t, "../examples/grid_matching_data.py")
	opts := matchingGenerated(t, fit, 4)
	cfg := matchingRecipe(t, "--tiny", "--generated-data", opts.GeneratedData, "--epochs", "2")
	if cfg.Training.Steps != 18 {
		t.Fatal(cfg.Training.Steps)
	}
	t.Setenv(gridMemoryPreflightEnv, "1")
	depth := 8
	cfg.Training.GridLoader = &arch.GridLoaderSpec{PrefetchBatches: &depth}
	base := t.TempDir()
	var draws []string
	run := func(start int, dir, path string, failFinal bool) (TrainResult, error) {
		opts.Resume = path
		opts.CheckpointDir = dir
		opts.CheckpointEvery = 1
		opts.ValEvery = 9
		return runGridTrainWithHooks(cfg, fit, opts, gridTrainHooks{
			step: func(tr GPUTrainer, b objectiveBatch, bs int, lr float32) (float32, error) {
				if start >= 18 || math.Abs(float64(lr)-.01*math.Pow(10, -2*float64(start/9)/49)) > 1e-9 || (b.grid.Count == 1) != (start%9 == 8) {
					t.Fatal("epoch or tail", start, lr, b.grid.Count)
				}
				row := fmt.Sprint(b.grid)
				if path == "" {
					draws = append(draws, row)
				} else if row != draws[start] {
					t.Fatal("changed draw", start)
				}
				start++
				if e := submitPreparedStepGPU(tr, b, bs, 0, lr); e != nil {
					return 0, e
				}
				return tr.CollectLossGPU()
			},
			evaluate: func(c *ArchConfig, tr GPUTrainer, d *data.GridDataset) (gridMetrics, error) {
				if failFinal && start == 18 {
					return gridMetrics{}, errors.New("injected final validation failure")
				}
				return evaluateGridDataset(c, tr, d)
			},
		})
	}
	full, err := run(0, base, "", false)
	if err != nil || len(draws) != 18 || !full.HasValLoss || !isFiniteLoss(full.LastValLoss) {
		t.Fatal(full, err)
	}
	a, err := resolveResumeManifest(base)
	if err != nil || len(a.Grid.Generated) == 0 || a.Optimizer.CommittedSteps != 18 {
		t.Fatal(err)
	}
	for _, step := range []int{3, 8, 9, 18} {
		resume := filepath.Join(base, resumeManifestFilename(step))
		opts = matchingGenerated(t, fit, 1)
		depth = 0
		if step == 18 {
			dir := t.TempDir()
			if _, err = run(9, dir, filepath.Join(base, resumeManifestFilename(9)), true); err == nil || !strings.Contains(err.Error(), "injected") {
				t.Fatal(err)
			}
			resume = gridFinalFailureManifest(t, dir)
			// Keep identical executable bytes but remove permission to launch.
			// An accidental worker start on this recovery path must fail.
			raw, e := os.ReadFile(opts.GeneratorLauncher)
			if e != nil {
				t.Fatal(e)
			}
			var launch struct {
				Argv    []string `json:"argv"`
				Workers int      `json:"workers"`
			}
			if e = json.Unmarshal(raw, &launch); e != nil {
				t.Fatal(e)
			}
			exe, e := os.ReadFile(launch.Argv[0])
			if e != nil {
				t.Fatal(e)
			}
			launch.Argv[0] = filepath.Join(dir, "nonexecutable")
			if e = os.WriteFile(launch.Argv[0], exe, 0600); e != nil {
				t.Fatal(e)
			}
			opts.GeneratorLauncher = filepath.Join(dir, "final-launcher.json")
			if e = atomicWriteJSON(opts.GeneratorLauncher, launch); e != nil {
				t.Fatal(e)
			}
		}
		dir := t.TempDir()
		got, err := run(step, dir, resume, false)
		if err != nil || got.LastValLoss != full.LastValLoss || got.LastLoss != full.LastLoss {
			t.Fatal(step, got, err)
		}
		b, err := resolveResumeManifest(dir)
		if err != nil || !reflect.DeepEqual(a.Grid, b.Grid) || a.Optimizer != b.Optimizer || !reflect.DeepEqual(a.Schedule, b.Schedule) {
			t.Fatal("checkpoint state", step, err)
		}
		assertGridArtifactEqual(t, base, dir, a.ModelFile)
		assertGridArtifactEqual(t, base, dir, a.StateFile)
	}
	opts.Resume = filepath.Join(base, resumeManifestFilename(3))
	opts.GeneratorLauncher = ""
	opts.GeneratedData = ""
	if _, err := runGridTrain(cfg, fit, opts); err == nil || !strings.Contains(err.Error(), "explicit") {
		t.Fatal("implicit resume", err)
	}
}

func TestGeneratedWorkerCrash(t *testing.T) {
	if !runInStrictFP32Process(t) {
		return
	}
	if !mlxAvailable() {
		t.Skip("MLX required")
	}
	fit, _ := prepareGridExample(t, "../examples/grid_matching_data.py")
	dir := filepath.Join(filepath.Dir(filepath.Dir(fit)), "src")
	file := filepath.Join(dir, "failure.py")
	raw, err := os.ReadFile("../examples/grid_generated.py")
	if err != nil {
		t.Fatal(err)
	}
	// A test-only worker crashes once on the fourth request. Neither its
	// executable nor its inputs change on restart.
	code := strings.Replace(string(raw), "        sources = []", `        if q["request"] == 3 and not Path(__file__).with_suffix(".once").exists():
            Path(__file__).with_suffix(".once").touch()
            sys.exit(23)
        sources = []`, 1)
	if err = os.WriteFile(file, []byte(code), 0600); err != nil {
		t.Fatal(err)
	}
	if out, err := exec.Command("python3", file, "setup", dir).CombinedOutput(); err != nil {
		t.Fatal(string(out), err)
	}
	opts := TrainOptions{GeneratedData: filepath.Join(dir, "generated.json"), GeneratorLauncher: filepath.Join(dir, "launcher.json"), CheckpointDir: t.TempDir(), CheckpointEvery: 1, ValEvery: 9}
	cfg := matchingRecipe(t, "--tiny", "--generated-data", opts.GeneratedData, "--epochs", "1")
	depth := 0
	cfg.Training.GridLoader = &arch.GridLoaderSpec{PrefetchBatches: &depth}
	t.Setenv(gridMemoryPreflightEnv, "0")
	if _, err = runGridTrain(cfg, fit, opts); err == nil || !strings.Contains(err.Error(), "request=3") || !strings.Contains(err.Error(), "completed step 3") {
		t.Fatal(err)
	}
	opts.Resume = gridFinalFailureManifest(t, opts.CheckpointDir)
	opts.CheckpointDir = t.TempDir()
	depth = 3
	if _, err = runGridTrain(cfg, fit, opts); err != nil {
		t.Fatal(err)
	}
	resumed := opts.CheckpointDir
	opts.Resume = ""
	opts.CheckpointDir = t.TempDir()
	if _, err = runGridTrain(cfg, fit, opts); err != nil {
		t.Fatal(err)
	}
	m, err := resolveResumeManifest(resumed)
	if err != nil {
		t.Fatal(err)
	}
	assertGridArtifactEqual(t, opts.CheckpointDir, resumed, m.ModelFile)
	assertGridArtifactEqual(t, opts.CheckpointDir, resumed, m.StateFile)
}

// A gated numerical comparison with a local converted model and fixed RGB pairs.
func TestGeneratedGridRealParity(t *testing.T) {
	root := os.Getenv("MIXLAB_GRID_MATCH_PARITY")
	if root == "" {
		t.Skip("set MIXLAB_GRID_MATCH_PARITY for the local RGB pack")
	}
	if !runInStrictFP32Process(t) {
		return
	}
	if !mlxAvailable() {
		t.Skip("MLX required")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	cfg := matchingRecipe(t, "--batch-size", "2")
	fit := filepath.Join(root, "prepared-fit", data.DatasetManifestFilename)
	tmp := t.TempDir()
	for _, suffix := range []string{"inputs", "paired_inputs", "targets", "loss_weights"} {
		name := "train_" + suffix + ".npy"
		raw, err := os.ReadFile(filepath.Join(root, name))
		if err != nil {
			t.Fatal(err)
		}
		if err = os.WriteFile(filepath.Join(tmp, name), raw, 0600); err != nil {
			t.Fatal(err)
		}
	}
	opts := generatedFixture(t, tmp, 3, "--fixed")
	val, err := data.OpenGridDataset(fit, "val")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = val.Close() }()
	ds, err := openGridSource(cfg, fit, opts, val)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = ds.Close() }()
	files, err := data.OpenGridDataset(fit, "train")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = files.Close() }()
	sampler, _ := data.NewGridSampler(ds.Len(), ds.seed)
	order := sampler.Snapshot().Order
	stream, err := ds.stream(t.Context(), cfg, sampler, 0, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = stream.Close() }()
	tensors, err := loadNPZ(filepath.Join(root, "starting.npz"))
	if err != nil {
		t.Fatal(err)
	}
	shapes, err := computeWeightShapes(cfg)
	if err != nil {
		t.Fatal(err)
	}
	weights := make([][]float32, len(shapes))
	for i, s := range shapes {
		weights[i] = tensors[strings.TrimPrefix(s.Name, "net.")].F32
	}
	left, p := matchingTrainer(t, cfg, weights)
	defer left.CloseTrainer()
	right, _ := matchingTrainer(t, cfg, weights)
	defer right.CloseTrainer()
	for j := 0; j < 3; j++ {
		a, err := files.ReadBatch(order[2*j:2*j+2], 2)
		if err != nil {
			t.Fatal(err)
		}
		b, _, err := stream.Next()
		if err != nil {
			t.Fatal(err)
		}
		for i, id := range a.IDs {
			if b.IDs[i] != fmt.Sprintf("0:%d", order[2*j+i]) || id != fmt.Sprintf("train_%d", order[2*j+i]) {
				t.Fatal(a.IDs, b.IDs)
			}
		}
		a.IDs = b.IDs
		if !reflect.DeepEqual(a, b) {
			t.Fatal("RGB tensors differ", j)
		}
		if j != 0 {
			continue
		}
		trace := func(tr GPUTrainer, b *data.GridBatch) *matchingTrace {
			inputs, err := makeGridInputs(p.Inputs, b)
			if err != nil {
				t.Fatal(err)
			}
			v := &matchingTrace{shapes: shapes}
			v.maps(t, "pair.", tr, p, inputs)
			v.grads(t, "pair.joint.", tr, inputs)
			return v
		}
		if !reflect.DeepEqual(trace(left, &a), trace(right, &b)) {
			t.Fatal("native logits or gradients diverged")
		}
		loss := matchingStep(t, left, &a)
		if loss != matchingStep(t, right, &b) || !reflect.DeepEqual(matchingState(t, left, 1), matchingState(t, right, 1)) {
			t.Fatal("SGD state or loss differs")
		}
		l, err := readTrainerWeights(left)
		if err != nil {
			t.Fatal(err)
		}
		r, err := readTrainerWeights(right)
		if err != nil || !slices.EqualFunc(l, r, slices.Equal[[]float32]) {
			t.Fatal("model or BN mismatch", err)
		}
		t.Logf("backend=%s exact logits, gradients, BCE=%.9g and SGD state", gpu.PrecisionBackend(), loss)
	}
}
