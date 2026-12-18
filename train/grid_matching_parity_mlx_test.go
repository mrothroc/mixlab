//go:build mlx && cgo && (darwin || linux)

package train

import (
	"crypto/sha256"
	"fmt"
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

// Keep external examples and converted starting tensors local. Open the
// prepared shards natively and verify them against the original NumPy data.
func TestGridMatchingParity(t *testing.T) {
	source := os.Getenv("MIXLAB_GRID_MATCH_PARITY")
	if source == "" {
		t.Skip("set MIXLAB_GRID_MATCH_PARITY to the local comparison directory")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	cfg := matchingRecipe(t, "--batch-size", "2")
	if os.Getenv("MLX_ENABLE_TF32") != "0" {
		t.Fatal("set MLX_ENABLE_TF32=0 for FP32 reference comparisons")
	}
	if _, err := gpu.ConfigurePrecision("float32", cfg.Training.AllowTF32); err != nil {
		t.Fatal(err)
	}
	if !mlxAvailable() {
		t.Skip("MLX required")
	}
	shapes, err := computeWeightShapes(cfg)
	if err != nil {
		t.Fatal(err)
	}
	start, err := loadNPZ(filepath.Join(source, "starting.npz"))
	if err != nil || len(start) != len(shapes) {
		t.Fatal("expected exact starting tensor inventory", err)
	}
	trace := &matchingTrace{shapes: shapes}
	w := make([][]float32, len(shapes))
	for i, s := range shapes {
		tensor := start[strings.TrimPrefix(s.Name, "net.")]
		if !slices.Equal(tensor.Shape, s.Shape) || tensor.DType != "<f4" {
			t.Fatal("invalid starting tensor", s.Name, tensor.Shape, tensor.DType)
		}
		w[i] = tensor.F32
		trace.weight("initial.", i, w[i])
	}

	open := func(kind, split string, size int) *data.GridDataset {
		ds, e := data.OpenGridDataset(filepath.Join(source, "prepared-"+kind, "mixlab.dataset.json"), split)
		if e != nil {
			t.Fatal(e)
		}
		t.Cleanup(func() { _ = ds.Close() })
		if e = checkGridGeometry(cfg, ds.Geometry, kind == "fit"); e != nil || ds.Len() != size {
			t.Fatal("fixture geometry or size", split, ds.Len(), e)
		}
		return ds
	}
	train := open("fit", "train", 6)
	val := open("fit", "val", 2)
	pred := open("predict", "predict", 2)
	read := func(ds *data.GridDataset, i int) data.GridBatch {
		b, e := ds.ReadBatch([]int{i, i + 1}, 2)
		if e != nil {
			t.Fatal(e)
		}
		if b.Count != 2 || b.IDs[0] == b.IDs[1] {
			t.Fatal("expected two distinct pairs")
		}
		t.Logf("row=%d backend=%s ids_sha256=%x", i, gpu.PrecisionBackend(), sha256.Sum256([]byte(fmt.Sprintf("%q", b.IDs))))
		return b
	}
	validation, prediction := read(val, 0), read(pred, 0)
	if !slices.Equal(validation.Inputs, prediction.Inputs) || !slices.Equal(validation.PairedInputs, prediction.PairedInputs) || len(prediction.Targets) != 0 {
		t.Fatal("prediction data must be the unlabeled validation inputs")
	}
	trace.batch("val.", validation)
	tr, p := matchingTrainer(t, cfg, w)
	defer tr.CloseTrainer()
	dir := t.TempDir()
	schedule, steps := buildTrainingScheduler(cfg.Training)
	saved, err := resumeScheduleFrom(cfg.Training, schedule, steps)
	if err != nil {
		t.Fatal(err)
	}
	// This fixture deliberately consumes fixed rows. The shuffled sampler
	// and prefetch cursor are covered by TestGridSGDReplayAcrossEpoch.
	ctx := resumableCheckpointContext{TrainPattern: filepath.Join(source, "prepared-fit", "mixlab.dataset.json"), Schedule: saved}
	for n := 1; n <= 2; n++ {
		key := fmt.Sprintf("%d.", n)
		b := read(train, 2*(n-1))
		trace.batch(key, b)
		inputs, e := makeGridInputs(p.Inputs, &b)
		if e != nil {
			t.Fatal(e)
		}
		trace.maps(t, key, tr, p, inputs)
		trace.grads(t, key+"joint.", tr, inputs)
		for _, branch := range []string{"x", "z"} {
			trace.branch(t, key, branch, w, inputs)
		}
		loss := matchingStep(t, tr, &b)
		trace.add(key+"loss", []int{1}, []float32{loss})
		w, err = readTrainerWeights(tr)
		if err != nil {
			t.Fatal(err)
		}
		for i := range w {
			trace.weight(key+"after.", i, w[i])
		}
		state := matchingState(t, tr, n)
		for _, tensor := range state.Tensors {
			if tensor.Kind != gpu.OptimizerStateSGDMomentum {
				t.Fatal("unexpected optimizer slot")
			}
			trace.weight(key+"velocity.", tensor.WeightIndex, tensor.Data)
		}
		artifacts, manifest, err := writeResumableCheckpoint(cfg, tr, shapes, dir, n, ctx)
		if err != nil {
			t.Fatal(err)
		}
		reloaded, _, err := loadGridWeights(artifacts.FinalPath, cfg, shapes, nil)
		if err != nil || !reflect.DeepEqual(w, reloaded) {
			t.Fatal("model/buffer reload mismatch", err)
		}
		evalInputs, e := makeGridInputs(p.Inputs, &validation)
		if e != nil {
			t.Fatal(e)
		}
		valLoss, e := gpu.TrainerEvaluateWithOutputs(tr.(*mlxGPUTrainer).handle, evalInputs, []string{"predictions"})
		if e != nil {
			t.Fatal(e)
		}
		trace.add(key+"val_loss", []int{1}, []float32{valLoss})
		expected, e := readTrainerOutput(tr, "predictions", p.Outputs[0].Shape)
		if e != nil {
			t.Fatal(e)
		}
		trace.predict(t, key, cfg, reloaded, prediction, expected)
		if n == 2 {
			third := read(train, 4)
			trace.batch("3.", third)
			checkMatchingReplay(t, tr, cfg, reloaded, manifest, &third)
		}
	}
	path := filepath.Join(dir, "trace.safetensors")
	if err := writeFloatSafetensorsAtomic(path, trace.tensors, map[string]string{}, false); err != nil {
		t.Fatal(err)
	}
	out, err := exec.Command("python3", "testdata/grid_matching_reference.py", path, source).CombinedOutput()
	t.Logf("CPU reference:\n%s", out)
	if err != nil {
		t.Fatal(err)
	}
}

func (a *matchingTrace) batch(key string, b data.GridBatch) {
	a.add(key+"x", []int{2, 255, 255, 3}, b.Inputs)
	a.add(key+"z", []int{2, 127, 127, 3}, b.PairedInputs)
	a.add(key+"target", []int{2, 33, 33, 1}, b.Targets)
	a.add(key+"mask", []int{2, 33, 33, 1}, b.LossWeights)
}

type matchingTrace struct {
	shapes  []WeightShape
	tensors []namedFloatTensor
}

func (a *matchingTrace) add(name string, shape []int, v []float32) {
	a.tensors = append(a.tensors, namedFloatTensor{Name: name, Shape: shape, Data: slices.Clone(v)})
}

func (a *matchingTrace) weight(prefix string, i int, v []float32) {
	s := a.shapes[i]
	a.add(prefix+strings.TrimPrefix(s.Name, "net."), s.Shape, v)
}

func matchingTrainer(t *testing.T, cfg *ArchConfig, w [][]float32) (GPUTrainer, *arch.Program) {
	t.Helper()
	p, err := arch.BuildGridIRProgram(cfg, true)
	if err != nil {
		t.Fatal(err)
	}
	tr, err := initGPUTrainer(p, cfg, w, nil)
	if err != nil {
		t.Fatal(err)
	}
	return tr, p
}

func (a *matchingTrace) maps(t *testing.T, key string, tr GPUTrainer, p *arch.Program, inputs []gpu.TensorInput) {
	h := tr.(*mlxGPUTrainer).handle
	read := func(label, name string, shape []int) {
		if _, err := gpu.TrainerComputeMeanSquareGrads(h, inputs, name); err != nil {
			t.Fatal(name, err)
		}
		v, err := gpu.TrainerReadOutput(h, name, shape)
		if err != nil {
			t.Fatal(name, err)
		}
		a.add(key+label, shape, v)
	}
	for _, r := range p.Contract.Representations {
		label := strings.TrimPrefix(r.Binding, "grid_custom_net_0_")
		switch label {
		case "xconv1", "zconv1", "xrelu1", "zrelu1", "xpool1", "zpool1", "xrelu2", "zrelu2", "xpool2", "zpool2", "xrelu3", "zrelu3", "xrelu4", "zrelu4", "xconv5", "zconv5", "response":
			read(label, r.Binding, r.Tensor.Shape)
		}
	}
	read("logits", "predictions", p.Outputs[0].Shape)
}

func (a *matchingTrace) grads(t *testing.T, key string, tr GPUTrainer, inputs []gpu.TensorInput) {
	h := tr.(*mlxGPUTrainer).handle
	if _, err := gpu.TrainerComputeMeanSquareGrads(h, inputs, "loss"); err != nil {
		t.Fatal(err)
	}
	loss, err := gpu.TrainerReadOutput(h, "loss", []int{1})
	if err != nil || !(loss[0] > 0) {
		t.Fatal(loss, err)
	}
	for i, s := range a.shapes {
		if s.IsBuffer || (strings.HasSuffix(s.Name, "_response") && !strings.HasSuffix(key, "joint.")) {
			continue
		}
		v := make([]float32, shapeProduct(s.Shape))
		if err := gpu.TrainerReadGrad(h, i, v); err != nil {
			t.Fatal(err)
		}
		// The diagnostic API differentiates the square of the scalar BCE.
		for j := range v {
			v[j] /= 2 * loss[0]
		}
		a.weight(key, i, v)
	}
}

// Keep the identical forward but detach the other tower from the correlation.
func (a *matchingTrace) branch(t *testing.T, key, branch string, w [][]float32, inputs []gpu.TensorInput) {
	cfg := matchingRecipe(t, "--batch-size", "2")
	ops := cfg.Blocks[0].Ops
	for i, op := range ops {
		if op.Op != "xcorr2d" {
			continue
		}
		frozen := 0
		if branch == "z" {
			frozen = 1
		}
		stop := arch.OpSpec{Op: "stop_gradient", Inputs: []string{op.Inputs[frozen]}, Output: "constant"}
		op.Inputs[frozen] = stop.Output
		cfg.Blocks[0].Ops = slices.Insert(ops, i, stop)
		tr, _ := matchingTrainer(t, cfg, w)
		defer tr.CloseTrainer()
		a.grads(t, key+branch+".", tr, inputs)
		return
	}
	t.Fatal("missing correlation")
}

func matchingStep(t *testing.T, tr GPUTrainer, b *data.GridBatch) float32 {
	t.Helper()
	if err := submitPreparedStepGPU(tr, objectiveBatch{grid: b}, b.BatchSize, 0, .01); err != nil {
		t.Fatal(err)
	}
	loss, err := tr.CollectLossGPU()
	if err != nil || !isFiniteLoss(float64(loss)) {
		t.Fatal(loss, err)
	}
	return loss
}

func matchingState(t *testing.T, tr GPUTrainer, step int) gpu.TrainerStateSnapshot {
	t.Helper()
	state, err := gpu.TrainerStateSnapshotRead(tr.(*mlxGPUTrainer).handle)
	if err != nil || int(state.Optimizer.CommittedSteps) != step {
		t.Fatal(step, err)
	}
	return state
}

func checkMatchingReplay(t *testing.T, tr GPUTrainer, cfg *ArchConfig, w [][]float32, path string, b *data.GridBatch) {
	manifest, err := resolveResumeManifest(path)
	if err != nil {
		t.Fatal(err)
	}
	loaded, err := loadResumeState(manifest)
	if err != nil {
		t.Fatal(err)
	}
	resumed, _ := matchingTrainer(t, cfg, w)
	defer resumed.CloseTrainer()
	if err := restoreResumableTrainerState(resumed, loaded); err != nil {
		t.Fatal(err)
	}
	if matchingStep(t, tr, b) != matchingStep(t, resumed, b) {
		t.Fatal("resumed loss differs")
	}
	left, err := readTrainerWeights(tr)
	if err != nil {
		t.Fatal(err)
	}
	right, err := readTrainerWeights(resumed)
	if err != nil || !reflect.DeepEqual(left, right) || !reflect.DeepEqual(matchingState(t, tr, 3), matchingState(t, resumed, 3)) {
		t.Fatal("resumed update differs", err)
	}
}

func (a *matchingTrace) predict(t *testing.T, key string, cfg *ArchConfig, w [][]float32, b data.GridBatch, expected []float32) {
	p, err := arch.BuildGridIRProgram(cfg, false)
	if err != nil {
		t.Fatal(err)
	}
	prog, err := gpu.LowerIRProgram(p)
	if err != nil {
		t.Fatal(err)
	}
	defer prog.Destroy()
	handles, err := uploadWeightHandles(a.shapes, w)
	if err != nil {
		t.Fatal(err)
	}
	defer gpu.FreeHandles(handles)
	run := func() []float32 {
		inputs, e := makeGridInputs(p.Inputs, &b)
		if e != nil {
			t.Fatal(e)
		}
		y, e := gpu.EvalProgramOutput(prog, handles, inputs, "predictions")
		if e != nil {
			t.Fatal(e)
		}
		return y
	}
	y := run()
	if !slices.Equal(y, expected) {
		t.Fatal("label-free prediction differs from evaluation after reload")
	}
	a.add(key+"eval", p.Outputs[0].Shape, y)
	b.Inputs = slices.Clone(b.Inputs)
	clear(b.Inputs[len(b.Inputs)/2:])
	if !slices.Equal(y[:len(y)/2], run()[:len(y)/2]) {
		t.Fatal("second search changed first prediction")
	}
}
