//go:build mlx && cgo && (darwin || linux)

package train

import (
	"math"
	"reflect"
	"runtime"
	"testing"
	"time"

	"github.com/mrothroc/mixlab/arch"
	"github.com/mrothroc/mixlab/data"
	"github.com/mrothroc/mixlab/gpu"
)

// An independent two-input, two-channel 1x1 encoder. The two towers are
// parameterized separately here so their derivatives can be summed explicitly.
type encoderBranch struct {
	data        []float32
	pixels      int
	mean, sigma [2]float64
	values      [][2]float64
}

func (a *encoderBranch) forward(w [][]float32, count int, training bool) {
	a.values = make([][2]float64, count*a.pixels)
	n := float64(len(a.values))
	for c := range 2 {
		for i := range a.values {
			v := float64(w[1][c])
			for j := range 2 {
				v += float64(a.data[2*i+j]) * float64(w[0][2*c+j])
			}
			a.values[i][c] = v
			a.mean[c] += v / n
		}
		for _, v := range a.values {
			d := v[c] - a.mean[c]
			a.sigma[c] += d * d / n
		}
		a.sigma[c] = math.Sqrt(a.sigma[c] + 1e-5)
		if !training {
			a.mean[c] = float64(w[4][c])
			a.sigma[c] = float64(w[5][c])
		}
		for i := range a.values {
			a.values[i][c] = (a.values[i][c] - a.mean[c]) / a.sigma[c]
		}
	}
}

func (a *encoderBranch) at(i int) int {
	if a.pixels == 6 {
		return i
	}
	return i/6*20 + (i%6/3+1)*5 + 1 + i%3
}

func encoderOracle(b data.GridBatch, w [][]float32, training bool) ([]float64, [2]encoderBranch) {
	towers := [2]encoderBranch{{data: b.Inputs, pixels: 20}, {data: b.PairedInputs, pixels: 6}}
	for i := range towers {
		towers[i].forward(w, b.Count, training)
	}
	out := make([]float64, b.Count*6)
	for i := range out {
		for c := range 2 {
			for _, a := range towers {
				out[i] += float64(w[6][c]) * (float64(w[2][c])*a.values[a.at(i)][c] + float64(w[3][c]))
			}
		}
	}
	return out, towers
}

// Compute each branch's contribution to the derivative of squared BCE,
// including sites outside the crop which contribute via the batch moments.
func (a encoderBranch) backward(b data.GridBatch, w [][]float32, y []float64) [][]float64 {
	grad := make([][]float64, len(w))
	for i := range grad {
		grad[i] = make([]float64, len(w[i]))
	}
	loss := 0.
	for i, v := range y {
		loss += (math.Log1p(math.Exp(v)) - float64(b.Targets[i])*v) * float64(b.LossWeights[i]) / float64(b.Count)
	}
	for c := range 2 {
		dx := make([]float64, len(a.values))
		var mean, projected float64
		for i, v := range y {
			q := a.at(i)
			h := a.values[q][c]
			d := 2 * loss * (1/(1+math.Exp(-v)) - float64(b.Targets[i])) * float64(b.LossWeights[i]) / float64(b.Count)
			grad[6][c] += d * (h*float64(w[2][c]) + float64(w[3][c]))
			d *= float64(w[6][c])
			grad[2][c] += d * h
			grad[3][c] += d
			dx[q] = d * float64(w[2][c])
			mean += dx[q] / float64(len(dx))
			projected += dx[q] * h / float64(len(dx))
		}
		for i, d := range dx {
			da := (d - mean - projected*a.values[i][c]) / a.sigma[c]
			grad[1][c] += da
			for j := range 2 {
				grad[0][2*c+j] += da * float64(a.data[2*i+j])
			}
		}
	}
	return grad
}

func encoderNear(t *testing.T, name string, got float32, want float64) {
	t.Helper()
	if math.IsNaN(float64(got)) || math.Abs(float64(got)-want) > 2e-5*(1+math.Abs(want)) {
		t.Fatalf("%s: got %g, want %.10g", name, got, want)
	}
}

func TestGridEncoderReferenceMetalOrCUDA(t *testing.T) {
	exerciseReferenceGridStep(t, referenceGridEncoder(t))
}

func exerciseReferenceGridStep(t *testing.T, cfg *ArchConfig) {
	t.Helper()
	if !mlxAvailable() {
		t.Skip("MLX required")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	bs := cfg.Training.BatchSize
	p, err := arch.BuildGridIRProgram(cfg, true)
	if err != nil {
		t.Fatal(err)
	}
	g, err := modelGridGeometry(cfg)
	if err != nil {
		t.Fatal(err)
	}
	b, err := data.NewGridBatch(g, bs)
	if err != nil {
		t.Fatal(err)
	}
	b.Count = bs
	for k, input := range [][]float32{b.Inputs, b.PairedInputs} {
		for i := range input {
			input[i] = float32((i*31+k*5)%73-36) / 37
		}
	}
	for i := range b.Targets {
		b.Targets[i] = float32(i % 2)
		b.LossWeights[i] = 1 / float32(len(b.Targets)/bs)
	}
	tr, err := initGPUTrainer(p, cfg, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer tr.CloseTrainer()
	start := time.Now()
	if err = submitPreparedStepGPU(tr, objectiveBatch{grid: &b}, bs, 0, .001); err != nil {
		t.Fatal(err)
	}
	loss, err := tr.CollectLossGPU()
	if err != nil || !isFiniteLoss(float64(loss)) || loss <= 0 {
		t.Fatal(loss, err)
	}
	stats, err := readOptimizerStats(tr)
	if err != nil || stats.CommittedSteps != 1 {
		t.Fatal(stats, err)
	}
	t.Logf("one committed step, loss=%g cold submit+collect=%s process MLX peak=%d bytes", loss, time.Since(start), gpu.MemoryStatsSnapshot().PeakBytes)
}

func TestGridEncoderSingleObservation(t *testing.T) {
	if !mlxAvailable() {
		t.Skip("MLX required")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	cfg, err := arch.ParseArchConfig([]byte(`{
 "input_adapter":{"kind":"grid","channels":1,"height":1,"width":2,"paired_grid":{"channels":1,"height":1,"width":2}},
 "dense_regression":{"output":"net.y","target_channels":1,"loss":"weighted_bce_logits"},
 "blocks":[{"type":"custom","name":"net","weights":[
 {"name":"g","shape":["1"]},{"name":"b","shape":["1"]},{"name":"m","shape":["1"]},{"name":"s","shape":["1"]}],
 "ops":[{"op":"add","inputs":["x","z"],"output":"pair"},
 {"op":"spatial_batch_norm","inputs":["pair","g","b","m","s"],"output":"y","params":{"rate":0.3}}]}],
 "training":{"objective":"dense_regression","batch_size":1,"steps":2,"optimizer":"adamw"}
 }`), "single")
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
	b, err := data.NewGridBatch(g, 1)
	if err != nil {
		t.Fatal(err)
	}
	b.Count = 1
	copy(b.Inputs, []float32{-1, 2})
	copy(b.PairedInputs, []float32{2, 5})
	copy(b.LossWeights, []float32{.5, .5})
	tr, err := initGPUTrainer(p, cfg, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer tr.CloseTrainer()
	if err = submitPreparedStepGPU(tr, objectiveBatch{grid: &b}, 1, 0, .001); err != nil {
		t.Fatal(err)
	}
	if _, err = tr.CollectLossGPU(); err != nil {
		t.Fatal(err)
	}
	w, err := readTrainerWeights(tr)
	if err != nil {
		t.Fatal(err)
	}
	encoderNear(t, "single mean", w[2][0], .3*4)
	encoderNear(t, "single sigma", w[3][0], .3*math.Sqrt(9+1e-5))
}

func TestGridEncoderBranchGradientsAndState(t *testing.T) {
	if !mlxAvailable() {
		t.Skip("MLX required")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	full := exerciseEncoder(t, 2, 2, false)
	reversed := exerciseEncoder(t, 2, 2, true)
	short := exerciseEncoder(t, 2, 1, false)
	actual := exerciseEncoder(t, 1, 1, false)
	for _, pair := range [][2][][]float32{{full, reversed}, {short, actual}} {
		for i, w := range pair[0] {
			for j, v := range w {
				encoderNear(t, "order or short batch gradient", v, float64(pair[1][i][j]))
			}
		}
	}
}

func exerciseEncoder(t *testing.T, batch, count int, reverse bool) [][]float32 {
	t.Helper()
	cfg, err := LoadArchConfig(encoderExample)
	if err != nil {
		t.Fatal(err)
	}
	cfg.InputAdapter.Channels, cfg.InputAdapter.PairedGrid.Channels = 2, 2
	cfg.Training.BatchSize = batch
	cfg.Blocks[0].Weights[0].Shape[3] = "2"
	if reverse {
		ops := cfg.Blocks[0].Ops
		ops[0], ops[1], ops[2], ops[3] = ops[2], ops[3], ops[0], ops[1]
	}
	p, err := arch.BuildGridIRProgram(cfg, true)
	if err != nil {
		t.Fatal(err)
	}
	g, err := modelGridGeometry(cfg)
	if err != nil {
		t.Fatal(err)
	}
	b, err := data.NewGridBatch(g, batch)
	if err != nil {
		t.Fatal(err)
	}
	b.Count = count
	for j, v := range [][]float32{b.Inputs, b.PairedInputs} {
		for i := range v {
			v[i] = float32(math.Sin(float64(i)*1.7) + float64((i+2*j)%5)*.3 + float64(j)*.6)
			if i >= len(v)*count/batch {
				v[i] = 1300
			}
		}
	}
	for i := range count * 6 {
		b.Targets[i] = float32((i / 2) % 2)
		b.LossWeights[i] = float32(i+1) / 27
	}
	w := [][]float32{{.7, -.32, .23, .55}, {.4, -.25}, {.89, 1.3}, {-.25, .61}, {0, 0}, {0, 0}, {-.63, .33}}
	tr, err := initGPUTrainer(p, cfg, w, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer tr.CloseTrainer()
	h := tr.(*mlxGPUTrainer).handle
	read := func() [][]float32 {
		got, e := readTrainerWeights(tr)
		if e != nil {
			t.Fatal(e)
		}
		return got
	}
	shapes, err := computeWeightShapes(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err = preflightGridTraining(tr, shapes, b, 0, .001); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(w, read()) {
		t.Fatal("preflight changed weights or running state")
	}
	inputs, err := makeGridInputs(p.Inputs, &b)
	if err != nil {
		t.Fatal(err)
	}
	y, towers := encoderOracle(b, w, true)
	if _, err = gpu.TrainerComputeMeanSquareGrads(h, inputs, "predictions"); err != nil {
		t.Fatal(err)
	}
	checkOutput := func(want []float64) {
		got, e := gpu.TrainerReadOutput(h, "predictions", p.Outputs[0].Shape)
		if e != nil {
			t.Fatal(e)
		}
		for i, v := range want {
			encoderNear(t, "prediction", got[i], v)
		}
	}
	checkOutput(y)
	if _, err = gpu.TrainerComputeMeanSquareGrads(h, inputs, "loss"); err != nil {
		t.Fatal(err)
	}
	gx, gz := towers[0].backward(b, w, y), towers[1].backward(b, w, y)
	if math.Abs(gx[0][0]) < 1e-4 || math.Abs(gz[0][0]) < 1e-4 {
		t.Fatal("degenerate gradient fixture")
	}
	grads := make([][]float32, len(w))
	for i := range w {
		grads[i] = make([]float32, len(w[i]))
		if err = gpu.TrainerReadGrad(h, i, grads[i]); err != nil {
			t.Fatal(err)
		}
		for j, v := range grads[i] {
			encoderNear(t, shapes[i].Name, v, gx[i][j]+gz[i][j])
		}
	}
	step := func() {
		if e := submitPreparedStepGPU(tr, objectiveBatch{grid: &b}, batch, 0, .001); e != nil {
			t.Fatal(e)
		}
		if _, e := tr.CollectLossGPU(); e != nil {
			t.Fatal(e)
		}
	}
	for range 2 {
		before := read()
		_, a := encoderOracle(b, before, true)
		step()
		after := read()
		for i := range 2 {
			encoderNear(t, "mean", after[4][i], .95*float64(before[4][i])+.025*(a[0].mean[i]+a[1].mean[i]))
			encoderNear(t, "sigma", after[5][i], .95*float64(before[5][i])+.025*(a[0].sigma[i]+a[1].sigma[i]))
		}
		want, _ := encoderOracle(b, after, false)
		if _, e := gpu.TrainerEvaluateWithOutputs(h, inputs, []string{"predictions"}); e != nil {
			t.Fatal(e)
		}
		checkOutput(want)
		if !reflect.DeepEqual(after, read()) {
			t.Fatal("validation changed weights")
		}
	}
	before := read()
	// Poison the loss separately from an otherwise finite (and changed) observation.
	b.LossWeights[0] = float32(math.NaN())
	b.Inputs[0] += 3
	step()
	stats, e := readOptimizerStats(tr)
	if e != nil || !stats.LastStepSkipped || stats.CommittedSteps != 2 || !reflect.DeepEqual(before, read()) {
		t.Fatal("failed update not rolled back", stats, e)
	}
	return grads
}
