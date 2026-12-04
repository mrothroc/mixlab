//go:build mlx && cgo && (darwin || linux)

package train

import (
	"math"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"

	"github.com/mrothroc/mixlab/arch"
	"github.com/mrothroc/mixlab/gpu"
)

func targetMaskConfig(t *testing.T) *ArchConfig {
	t.Helper()
	cfg, err := arch.ParseArchConfig([]byte(`{
	 "name":"target_masks","input_adapter":{"kind":"grid","channels":2,"height":2,"width":2,"vector_dim":2},
	 "dense_regression":{"output":"net.y","target_channels":2},
	 "blocks":[{"type":"custom","name":"net","weights":[{"name":"w","shape":["B","IH","IW","C"],"init":{"kind":"zero"}}],
	 "ops":[{"op":"add","inputs":["x","w"],"output":"y"}]}],
	 "training":{"objective":"dense_regression","batch_size":2,"steps":10,"warmup_steps":0,"hold_steps":0,"lr":0.01,"optimizer":"adamw","weight_decay":0}
	}`), "target_masks")
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

func TestGridTargetMasksNativeLossGradients(t *testing.T) {
	if !mlxAvailable() {
		t.Skip("MLX required")
	}
	manifest := prepareTargetMaskGrid(t, "per_target")
	shared := prepareTargetMaskGrid(t, "shared")
	repeated := prepareTargetMaskGrid(t, "repeated")
	var sharedGrad []float32
	for _, name := range []string{"example", "large_fill", "opposite_extremes", "empty", "shared", "repeated"} {
		t.Run(name, func(t *testing.T) {
			runtime.LockOSThread()
			defer runtime.UnlockOSThread()
			path := manifest
			if name == "shared" {
				path = shared
			} else if name == "repeated" {
				path = repeated
			}
			b := targetMaskBatch(t, path)
			if name == "empty" {
				clear(b.LossMask)
			}
			if name == "large_fill" || name == "empty" {
				for i, mask := range b.LossMask {
					if mask == 0 {
						b.Targets[i] = 1e30
					}
				}
			}
			weights := make([]float32, len(b.Targets))
			if name == "opposite_extremes" {
				for i, mask := range b.LossMask {
					if mask == 0 {
						b.Targets[i], weights[i] = math.MaxFloat32, -math.MaxFloat32
					}
				}
			}
			cfg := targetMaskConfig(t)
			p, err := arch.BuildGridIRProgram(cfg, true)
			if err != nil {
				t.Fatal(err)
			}
			tr, err := initGPUTrainer(p, cfg, [][]float32{weights}, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer tr.CloseTrainer()
			inputs, err := makeGridInputs(p.Inputs, &b)
			if err != nil {
				t.Fatal(err)
			}
			handle := tr.(*mlxGPUTrainer).handle
			loss, err := gpu.TrainerEvaluate(handle, inputs)
			if err != nil {
				t.Fatal(err)
			}
			var sum, count float32
			for i, mask := range b.LossMask {
				if mask != 0 {
					sum += b.Targets[i] * b.Targets[i]
					count++
				}
			}
			wantLoss := sum / max(count, 1)
			if !isFiniteLoss(float64(loss)) || math.Abs(float64(loss-wantLoss)) > 1e-6 {
				t.Fatalf("loss=%g want=%g valid=%g", loss, wantLoss, count)
			}
			// The diagnostic API differentiates mean(output^2). For scalar loss,
			// divide by 2*loss to recover d(loss)/d(each prediction weight).
			if _, err = gpu.TrainerComputeMeanSquareGrads(handle, inputs, "loss"); err != nil {
				t.Fatal(err)
			}
			grad := make([]float32, len(b.Targets))
			if err = gpu.TrainerReadGrad(handle, 0, grad); err != nil {
				t.Fatal(err)
			}
			for i := range grad {
				if loss != 0 {
					grad[i] /= 2 * loss
				}
				want := float32(0)
				if b.LossMask[i] != 0 {
					want = -2 * b.Targets[i] / count
				}
				if !isFiniteLoss(float64(grad[i])) || math.Abs(float64(grad[i]-want)) > 1e-6 {
					t.Fatalf("gradient[%d]=%g want=%g", i, grad[i], want)
				}
			}
			if name == "shared" {
				sharedGrad = grad
			} else if name == "repeated" && !reflect.DeepEqual(grad, sharedGrad) {
				t.Fatal("shared and per-target repeated gradients differ")
			}
			t.Logf("loss=%g valid=%g gradients=%v", loss, count, grad)
		})
	}
}

func TestGridTargetMasksTrainingValidationResume(t *testing.T) {
	if !mlxAvailable() {
		t.Skip("MLX required")
	}
	manifest := prepareTargetMaskGrid(t, "per_target")
	cfg := targetMaskConfig(t)
	dir := t.TempDir()
	fullDir, resumeDir := filepath.Join(dir, "full"), filepath.Join(dir, "resume")
	full, err := runGridTrain(cfg, manifest, TrainOptions{CheckpointDir: fullDir, CheckpointEvery: 5, ValEvery: 5})
	if err != nil {
		t.Fatal(err)
	}
	if full.FirstLoss != 7.5 || !full.HasValLoss || !isFiniteLoss(full.LastValLoss) || full.LastValLoss >= 7.5 || full.LastLoss >= full.FirstLoss {
		t.Fatalf("training did not improve: %+v", full)
	}
	checkpoint := filepath.Join(fullDir, resumeManifestFilename(5))
	resumed, err := runGridTrain(cfg, manifest, TrainOptions{Resume: checkpoint, CheckpointDir: resumeDir, CheckpointEvery: 5, ValEvery: 5})
	if err != nil || full.LastLoss != resumed.LastLoss || full.LastValLoss != resumed.LastValLoss {
		t.Fatal("resume loss mismatch", full, resumed, err)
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
	if err != nil || !reflect.DeepEqual(sa.Trainer, sb.Trainer) || !reflect.DeepEqual(a.Grid, b.Grid) {
		t.Fatal("optimizer/sampler replay mismatch", err)
	}
	shapes, err := computeWeightShapes(cfg)
	if err != nil {
		t.Fatal(err)
	}
	wa, err := loadSafetensorsWeights(sa.ModelPath, shapes)
	if err != nil {
		t.Fatal(err)
	}
	wb, err := loadSafetensorsWeights(sb.ModelPath, shapes)
	if err != nil || !reflect.DeepEqual(wa, wb) {
		t.Fatal("model replay mismatch", err)
	}
	path := filepath.Join(filepath.Dir(manifest), "train_00000.grid")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	raw[len(raw)-10] ^= 1 // First mask plane, before two vector float32s.
	if err = os.WriteFile(path, raw, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err = runGridTrain(cfg, manifest, TrainOptions{Resume: checkpoint, ValEvery: 5}); err == nil || !strings.Contains(err.Error(), "dataset") {
		t.Fatal("accepted changed mask on resume", err)
	}
}
