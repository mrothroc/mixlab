package train

import (
	"encoding/json"
	"math"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"testing"

	"github.com/mrothroc/mixlab/arch"
)

func matchingRecipe(t *testing.T, args ...string) *ArchConfig {
	t.Helper()
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("python3 required")
	}
	raw, err := exec.Command("python3", append([]string{"../examples/grid_matching_recipe.py"}, args...)...).CombinedOutput()
	if err != nil {
		t.Fatalf("recipe: %s: %v", raw, err)
	}
	cfg, err := arch.ParseArchConfig(raw, "matching")
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

func TestGridSGDRecipe(t *testing.T) {
	cfg := matchingRecipe(t)
	if cfg.Training.BatchSize != 8 {
		t.Fatal(cfg.Training.BatchSize)
	}
	shapes, err := computeWeightShapes(cfg)
	if err != nil {
		t.Fatal(err)
	}
	report, _ := optimizerReportForTest(t, cfg, shapes)
	if len(shapes) != 30 || report.BufferTensors != 10 {
		t.Fatal(report)
	}
	for i, s := range shapes {
		if len(s.Shape) == 4 {
			want := math.Sqrt(2 / float64(s.Shape[0]*s.Shape[1]*s.Shape[2]))
			if s.InitMode != "custom_normal" || math.Abs(s.InitScale-want) > 1e-12 || !shapes[i+1].InitZero {
				t.Fatalf("kernel %s init %s %g want %g and zero bias", s.Name, s.InitMode, s.InitScale, want)
			}
		}
	}
	b := gridBenchmarkBatch(t, cfg)
	if len(b.PairedInputs) != 8*127*127*3 || len(b.LossWeights) != 8*33*33 || len(b.Targets) != len(b.LossWeights) {
		t.Fatal("benchmark does not bind paired geometry")
	}
	for i := range 8 {
		var mass float64
		for _, w := range b.LossWeights[i*1089 : (i+1)*1089] {
			mass += float64(w)
		}
		if math.Abs(mass-1) > 1e-6 {
			t.Fatal("pair "+strconv.Itoa(i), mass)
		}
	}
}

func gridSGDFixture(t *testing.T) string {
	t.Helper()
	raw, err := os.ReadFile("../examples/grid_matching_tiny.json")
	if err != nil {
		t.Fatal(err)
	}
	return strings.Replace(string(raw), `"lr": 0.03, "optimizer": "adamw", "weight_decay": 0,`,
		`"lr":0.01, "optimizer":"sgd_coupled","weight_decay":0.0005,
		"grid_sgd":{"momentum":0.9,"conv_bias_lr_multiplier":2,"norm_scale_lr_multiplier":2},
		"grid_epoch_decay":{"epochs":50,"final_lr":0.0001},`, 1)
}

func gridSGDConfig(t *testing.T) *ArchConfig {
	t.Helper()
	cfg, err := arch.ParseArchConfig([]byte(gridSGDFixture(t)), "paired")
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

func TestGridSGDPolicy(t *testing.T) {
	// Deliberately avoid recipe names and equal rates: swapping bias and
	// gamma roles must not pass this check.
	rawConfig := strings.NewReplacer(`"b1"`, `"vector"`, `"gain1"`, `"factor"`,
		`"conv_bias_lr_multiplier":2`, `"conv_bias_lr_multiplier":3`).Replace(gridSGDFixture(t))
	cfg, err := arch.ParseArchConfig([]byte(rawConfig), "renamed")
	if err != nil {
		t.Fatal(err)
	}
	raw, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	reparsed, err := arch.ParseArchConfig(raw, "reparse")
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []*ArchConfig{cfg, reparsed} {
		r, spec := optimizerReportForTest(t, c, nil)
		if len(r.Tensors) != 10 || r.BufferTensors != 4 || spec.MaxGradNorm != 0 {
			t.Fatal(r)
		}
		for i, w := range r.Tensors {
			if w.Buffer {
				if w.GroupIndex != nil {
					t.Fatal(w)
				}
				continue
			}
			rate := float32(.01)
			switch i {
			case 1:
				rate = .03
			case 2, 6:
				rate = .02
			}
			decay := float32(0)
			if i == 0 {
				decay = .0005
			}
			if w.Optimizer != "sgd_coupled" || *w.ConfiguredLR != rate || w.EffectiveWeightDecay != decay || w.DecayEligible != (i == 0) {
				t.Fatal(w)
			}
			if g := spec.Groups[*w.GroupIndex]; g.Beta1 != .9 || g.Nesterov {
				t.Fatal(g)
			}
		}
	}
}

func TestGridSGDRequiresPairs(t *testing.T) {
	raw, err := os.ReadFile("../examples/grid_regression_tiny.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, policy := range []string{
		`"optimizer":"sgd_coupled", "grid_sgd":{"conv_bias_lr_multiplier":2,"norm_scale_lr_multiplier":2}`,
		`"optimizer":"adamw", "grid_epoch_decay":{"epochs":5,"final_lr":0.0001}`,
	} {
		modified := strings.Replace(string(raw), `"optimizer": "adamw"`, policy, 1)
		if _, err := arch.ParseArchConfig([]byte(modified), "unpaired"); err == nil || !strings.Contains(err.Error(), "paired_grid") {
			t.Fatal(policy, err)
		}
	}
}

func TestGridSGDInvalid(t *testing.T) {
	base := gridSGDFixture(t)
	for _, change := range [][2]string{
		{`"sgd_coupled"`, `"adamw"`},
		{`"momentum":0.9`, `"momentum":1`},
		{`"conv_bias_lr_multiplier":2`, `"conv_bias_lr_multiplier":-1`},
		{`"norm_scale_lr_multiplier":2`, `"norm_scale_lr_multiplier":0`},
		{`"weight_decay":0.0005`, `"matrix_lr":0.4`},
		{`"weight_decay":0.0005`, `"weight_decay_policy":"all"`},
		{`"epochs":50`, `"epochs":1`},
		{`"final_lr":0.0001`, `"final_lr":0`},
		{`"final_lr":0.0001`, `"final_lr":1`},
		{`"warmup_steps": 0`, `"warmup_steps": 1`},
		{`"hold_steps": 0`, `"lr_schedule_steps":5`},
		{`"hold_steps": 0`, `"phases":[{"steps":2,"lr":0.01}]`},
		{`"k1", "b1"`, `"k1", "gain1"`},
	} {
		raw := strings.Replace(base, change[0], change[1], 1)
		if _, err := arch.ParseArchConfig([]byte(raw), "bad"); err == nil || raw == base {
			t.Errorf("did not reject %v", change)
		}
	}
}

func TestGridSGDEpochHorizon(t *testing.T) {
	spec := gridSGDConfig(t).Training
	s, n := buildTrainingScheduler(spec)
	saved, err := resumeScheduleFrom(spec, s, n)
	if err != nil || saved.Kind != "grid_epoch_log" {
		t.Fatal(saved, err)
	}
	restored, _, err := schedulerForResume(saved, n*100)
	if err != nil {
		t.Fatal(err)
	}
	broken := saved
	broken.GridEpoch = nil
	if _, _, err := schedulerForResume(broken, n); err == nil {
		t.Fatal("restored a checkpoint without its epoch policy")
	}
	for _, epoch := range []int{1, 2, 49, 50, 51, 55, 100} {
		want := .01 * math.Pow(10, -2*float64(min(epoch, 50)-1)/49)
		for _, sched := range []trainingScheduler{s, restored} {
			got := gridBatchLR(sched, 999, epoch-1)
			if !(math.Abs(float64(got)-want) < 1e-6*want) {
				t.Fatalf("epoch %d lr %g want %g", epoch, got, want)
			}
		}
	}
}
