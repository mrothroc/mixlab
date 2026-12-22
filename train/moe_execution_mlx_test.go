//go:build mlx && cgo && (darwin || linux)

package train

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/mrothroc/mixlab/gpu"
)

func moeExecutionConfig(t *testing.T, n, e, k, seed int, shared bool) *ArchConfig {
	t.Helper()
	pair := fmt.Sprintf(`{"type":"plain","heads":4},{"type":"moe","num_experts":%d,"top_k":%d,"weight_group":"bank"}`, e, k)
	if shared {
		pair += "," + pair
	}
	cfg, err := ParseArchConfig([]byte(fmt.Sprintf(`{
 "name":"moe_dispatch","model_dim":128,"mlp_mult":2,"vocab_size":256,"seq_len":%d,
 "parallel_residual":%t,"blocks":[%s],
 "training":{"batch_tokens":%d,"steps":100,"optimizer":"adamw","lr":0.0001,"seed":%d,"grad_clip":1}
 }`, n, shared, pair, n, seed)), "moe_dispatch")
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

func moeExecutionTrainer(t *testing.T, cfg *ArchConfig, eval bool, weights [][]float32) *mlxGPUTrainer {
	t.Helper()
	build := BuildIRProgramFromConfig
	if eval {
		build = BuildEvalIRProgramFromConfig
	}
	p, err := build(cfg)
	if err != nil {
		t.Fatal(err)
	}
	tr, err := initGPUTrainer(p, cfg, weights, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { tr.CloseTrainer() })
	return tr.(*mlxGPUTrainer)
}

func compareMoEValues(t *testing.T, label string, x, y []float32) {
	t.Helper()
	if len(x) != len(y) {
		t.Fatalf("%s: lengths %d and %d", label, len(x), len(y))
	}
	for i, v := range x {
		if math.IsInf(float64(v), 0) || !(math.Abs(float64(v-y[i])) <= 2e-5+2e-4*math.Abs(float64(v))) {
			t.Fatalf("%s[%d]: %g vs %g", label, i, v, y[i])
		}
	}
}

func TestMoESparseTrainer(t *testing.T) {
	if !runInStrictFP32Process(t) {
		return
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if !mlxAvailable() {
		t.Skip("MLX unavailable")
	}
	const n = 128
	cfg := moeExecutionConfig(t, n, 8, 2, 41, true)
	rng := rand.New(rand.NewSource(41))
	train := func(tr *mlxGPUTrainer, x, y []int) float32 {
		loss, err := tr.TrainStepGPU(x, y, 1, n, float32(cfg.Training.LR))
		if err != nil {
			t.Fatal(err)
		}
		return loss
	}
	read := func(tr *mlxGPUTrainer) [][]float32 {
		v, err := tr.ReadWeights()
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	t.Setenv("MIXLAB_MOE_PATH", "dense")
	dense := moeExecutionTrainer(t, cfg, false, nil)
	initial := read(dense)
	sparse := moeExecutionTrainer(t, cfg, false, initial)
	for step := 0; step < 3; step++ {
		x, y := generateSyntheticBatch(rng, n, cfg.VocabSize)
		t.Setenv("MIXLAB_MOE_PATH", "dense")
		want := train(dense, x, y)
		t.Setenv("MIXLAB_MOE_PATH", "sorted")
		got := train(sparse, x, y)
		compareMoEValues(t, "loss", []float32{want}, []float32{got})
		ref, weights := read(dense), read(sparse)
		for i, w := range ref {
			compareMoEValues(t, sparse.shapes[i].Name, w, weights[i])
		}
		if step == 1 {
			state, err := sparse.ReadTrainerState()
			if err != nil {
				t.Fatal(err)
			}
			resumed := moeExecutionTrainer(t, cfg, false, weights)
			if err := resumed.RestoreTrainerState(state); err != nil {
				t.Fatal(err)
			}
			if err := resumed.SetTrainingStepGPU(step + 1); err != nil {
				t.Fatal(err)
			}
			sparse = resumed
		}
	}
	// Switch programs, roll back the live tensors (including shared experts)
	// and compare with a fresh reference at step zero.
	eval, err := BuildEvalIRProgramFromConfig(cfg)
	if err != nil {
		t.Fatal(err)
	}
	x, y := generateSyntheticBatch(rng, n, cfg.VocabSize)
	logits := func(tr *mlxGPUTrainer) []float32 {
		if _, err := tr.EvaluateGPU(x, y, 1, n); err != nil {
			t.Fatal(err)
		}
		out, err := tr.ReadOutput("logits", []int{n, cfg.VocabSize})
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	if err := sparse.SetProgramGPU(eval); err != nil {
		t.Fatal(err)
	}
	before := logits(sparse)
	for i, w := range initial {
		if err := gpu.TrainerSetWeight(sparse.handle, i, w); err != nil {
			t.Fatal(err)
		}
	}
	after := logits(sparse)
	if slices.Equal(before, after) {
		t.Fatal("stale weights after rollback")
	}
	t.Setenv("MIXLAB_MOE_PATH", "dense")
	compareMoEValues(t, "rollback", logits(moeExecutionTrainer(t, cfg, true, initial)), after)
}

func TestMoESparseBF16Fallback(t *testing.T) {
	if !runInStrictFP32Process(t) {
		return
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if !mlxAvailable() {
		t.Skip("MLX unavailable")
	}
	cfg := moeExecutionConfig(t, 128, 16, 2, 41, false)
	cfg.Training.ComputeDType = "bf16"
	x, y := generateSyntheticBatch(rand.New(rand.NewSource(43)), 128, cfg.VocabSize)
	run := func(path string) []float32 {
		t.Setenv("MIXLAB_MOE_PATH", path)
		tr := moeExecutionTrainer(t, cfg, false, nil)
		if _, err := tr.TrainStepGPU(x, y, 1, 128, float32(cfg.Training.LR)); err != nil {
			t.Fatal(err)
		}
		if _, err := tr.EvaluateGPU(x, y, 1, 128); err != nil {
			t.Fatal(err)
		}
		logits, err := tr.ReadOutput("logits", []int{128, cfg.VocabSize})
		if err != nil {
			t.Fatal(err)
		}
		return logits
	}
	if !slices.Equal(run("dense"), run("sorted")) {
		t.Fatal("BF16 must keep exact dense behavior")
	}
}

// Run a single shape and path per process to isolate compilation and MLX peak
// counters. MIXLAB_MOE_BENCH=mode,N,E,K,seed where mode is train or replay.
func TestMoEExecutionTiming(t *testing.T) {
	spec := os.Getenv("MIXLAB_MOE_BENCH")
	if spec == "" {
		t.Skip("set MIXLAB_MOE_BENCH to measure one workload")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	strict := false
	if _, err := gpu.ConfigurePrecision("float32", &strict); err != nil {
		t.Fatal(err)
	}
	if !mlxAvailable() {
		t.Fatal("MLX unavailable")
	}
	var n, e, k, seed int
	mode, values, _ := strings.Cut(spec, ",")
	if _, err := fmt.Sscanf(values, "%d,%d,%d,%d", &n, &e, &k, &seed); err != nil || (mode != "train" && mode != "replay") {
		t.Fatalf("bad benchmark %q", spec)
	}
	cfg := moeExecutionConfig(t, n, e, k, seed, false)
	// Match the process policy above; CUDA otherwise defaults to TF32.
	cfg.Training.AllowTF32 = &strict
	tr := moeExecutionTrainer(t, cfg, mode == "replay", nil)
	rng := rand.New(rand.NewSource(int64(seed)))
	var samples []int64
	var losses []float32
	var tokens []int
	for i := 0; i < 55; i++ {
		x, y := generateSyntheticBatch(rng, n, cfg.VocabSize)
		start := time.Now()
		if mode == "train" {
			loss, err := tr.TrainStepGPU(x, y, 1, n, float32(cfg.Training.LR))
			if err != nil || !(loss > 0) || math.IsInf(float64(loss), 0) {
				t.Fatalf("step %d: %g %v", i, loss, err)
			}
			losses = append(losses, loss)
		} else {
			sample, err := generateReplaySample(cfg, tr, GenerateOptions{MaxTokens: 1, TopK: 1}, -1, rng, nil)
			if err != nil {
				t.Fatal(err)
			}
			tokens = append(tokens, sample.tokens[len(sample.tokens)-1])
		}
		if err := tr.FlushGPU(); err != nil {
			t.Fatal(err)
		}
		samples = append(samples, time.Since(start).Nanoseconds())
	}
	stats, err := tr.CompileStatsGPU()
	if err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(map[string]any{"spec": spec, "ns": samples, "loss": losses, "tokens": tokens, "memory": gpu.MemoryStatsSnapshot(), "cache": stats})
	if err != nil {
		t.Fatal(err)
	}
	fmt.Printf("moe_bench %s\n", data)
}
