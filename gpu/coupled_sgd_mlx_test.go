//go:build mlx && cgo && (darwin || linux)

package gpu

import (
	"math"
	"testing"
)

func TestCoupledSGDMomentum(t *testing.T) {
	lockMLXThread(t)
	if !Available() {
		t.Skip("MLX required")
	}
	p := optimizerGuardLinearProgram(t)
	defer p.Destroy()
	for _, tc := range []struct {
		kind  OptimizerKind
		decay bool
	}{{OptimizerSGDCoupled, true}, {OptimizerSGDCoupled, false}, {OptimizerSGD, true}} {
		g := OptimizerGroup{Kind: tc.kind, LR: .1, Beta1: .9, WeightDecay: .2}
		tr := optimizerGuardTrainer(t, p, 2, g, tc.decay)
		w, v := 2., 0.
		for i, grad := range []float64{.25, -.5, .125} {
			if _, err := TrainerStep(tr, optimizerGuardInput(float32(grad))); err != nil {
				t.Fatal(err)
			}
			v = .9*v + grad
			if tc.decay {
				if tc.kind == OptimizerSGDCoupled {
					v += .2 * w
				} else {
					w -= .1 * .2 * w
				}
			}
			w -= .1 * v
			s, err := TrainerStateSnapshotRead(tr)
			if err != nil || len(s.Tensors) != 1 || s.Tensors[0].Kind != OptimizerStateSGDMomentum {
				t.Fatal(s, err)
			}
			got, velocity := readOptimizerGuardWeight(t, tr), s.Tensors[0].Data[0]
			if !(math.Abs(float64(got)-w) < 2e-6 && math.Abs(float64(velocity)-v) < 2e-6) {
				t.Fatalf("%+v update %d: w=%g v=%g want %g %g", tc, i+1, got, velocity, w, v)
			}
		}
	}
}
