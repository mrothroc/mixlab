//go:build mlx && cgo && (darwin || linux)

package gpu

import (
	"math"
	"math/rand"
	"slices"
	"testing"

	ir "github.com/mrothroc/mixlab/arch"
)

// Direct NHWC window sums and the two adjoints of dot(scores, cotangent).
// No group packing, transposes, or backend shape inference in the oracle.
func directXCorr(z, x, cot []float32, batch, h, w, H, W, c int) (y, dz, dx []float64) {
	y = make([]float64, len(cot))
	dz = make([]float64, len(z))
	dx = make([]float64, len(x))
	for b := range batch {
		for i := 0; i <= H-h; i++ {
			for j := 0; j <= W-w; j++ {
				p := (b*(H-h+1)+i)*(W-w+1) + j
				for u := range h {
					zi := (b*h + u) * w * c
					xi := ((b*H+i+u)*W + j) * c
					for k := range w * c {
						zv, xv := float64(z[zi+k]), float64(x[xi+k])
						y[p] += zv * xv
						dz[zi+k] += float64(cot[p]) * xv
						dx[xi+k] += float64(cot[p]) * zv
					}
				}
			}
		}
	}
	return
}

func checkXCorr(t *testing.T, label string, got []float32, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatal(label, len(got), len(want))
	}
	var worst, diff, ref float64
	for i, v := range got {
		d := math.Abs(float64(v) - want[i])
		if !(d <= tol) {
			t.Fatalf("%s[%d] = %g want %g (abs %g, limit %g)", label, i, v, want[i], d, tol)
		}
		worst = max(worst, d)
		diff += d * d
		ref += want[i] * want[i]
	}
	t.Logf("%s max_abs=%.7g scaled_l2=%.7g", label, worst, math.Sqrt(diff/max(1, ref)))
}

func TestGridXCorrScoresAndBothAdjoints(t *testing.T) {
	if !runInStrictFP32Process(t) {
		return
	}
	lockMLXThread(t)
	if !Available() {
		t.Skip("MLX required")
	}
	for _, d := range []struct {
		name             string
		b, h, w, H, W, c int
	}{
		{"asymmetric", 3, 2, 3, 4, 7, 2},
		{"exact_fit", 2, 3, 2, 3, 2, 3},
		{"one_pixel", 1, 1, 1, 3, 4, 1},
		{"reference", 8, 17, 17, 49, 49, 32},
	} {
		t.Run(d.name, func(t *testing.T) {
			lockMLXThread(t)
			rng := rand.New(rand.NewSource(324))
			data := func(n int) []float32 {
				v := make([]float32, n)
				for j := range v {
					v[j] = .5*rng.Float32() - .25
				}
				return v
			}
			z := data(d.b * d.h * d.w * d.c)
			x := data(d.b * d.H * d.W * d.c)
			shape := []int{d.b, d.H - d.h + 1, d.W - d.w + 1, 1}
			n := shape[0] * shape[1] * shape[2]
			cot := data(n)
			if d.name == "asymmetric" {
				clear(cot[n-n/d.b:])
			}
			y, dz, dx := directXCorr(z, x, cot, d.b, d.h, d.w, d.H, d.W, d.c)
			// Use handles for both activations so the existing diagnostic differentiates both.
			p := ir.NewProgram(2)
			p.DeclareInput("upstream", ir.TensorFloat32, shape)
			p.AddOp(ir.OpXCorr2D, []string{"w0", "w1"}, []string{"scores"}, nil, nil)
			p.DeclareOutput("scores", ir.TensorFloat32, shape)
			p.Mul("scores", "upstream", "weighted")
			p.Reshape("weighted", []int{n}, "flat")
			p.MeanAxis("flat", 0, "mean")
			p.ScalarMul("mean", float32(n), "dot")
			p.DeclareOutput("dot", ir.TensorFloat32, []int{1})
			gp, err := LowerIRProgram(p)
			if err != nil {
				t.Fatal(err)
			}
			defer gp.Destroy()
			if gp.opTypes[0] != OpXCorr2D {
				t.Fatal(gp.opTypes)
			}
			upload := func(v []float32, shape []int) int64 {
				h, e := FromDataShape(v, shape)
				if e != nil {
					t.Fatal(e)
				}
				t.Cleanup(func() { FreeHandles([]int64{h}) })
				return h
			}
			zs, xs := []int{d.b, d.h, d.w, d.c}, []int{d.b, d.H, d.W, d.c}
			handles := []int64{upload(z, zs), upload(x, xs)}
			inputs := []TensorInput{{Name: "upstream", DType: TensorFloat32, Shape: shape, Data: cot}}
			got, err := EvalProgramOutput(gp, handles, inputs, "scores")
			if err != nil {
				t.Fatal(err)
			}
			tol := 2e-6
			if d.name == "reference" {
				tol = 2e-4
			}
			checkXCorr(t, "scores", got, y, tol)
			if d.name == "asymmetric" {
				tr, e := CreateTrainer(gp, handles, TrainerOptimizerSpec{
					Groups:  []OptimizerGroup{{Kind: OptimizerSGD, LR: .01}},
					Weights: []WeightOptimizer{{}, {}}, DefaultBaseLR: .01,
				})
				if e != nil {
					t.Fatal(e)
				}
				defer TrainerDestroy(tr)
				if _, e = TrainerComputeMeanSquareGrads(tr, inputs, "scores"); e != nil {
					t.Fatal(e)
				}
				for _, read := range []func(TrainerHandle, string, []int) ([]float32, error){TrainerReadOutput, TrainerReadCachedOutput} {
					values, err := read(tr, "scores", shape)
					if err != nil {
						t.Fatal(err)
					}
					checkXCorr(t, "trainer response", values, y, tol)
				}
			}
			_, grads, err := EvalProgramGradientsForOutput(gp, handles, inputs, "dot")
			if err != nil {
				t.Fatal(err)
			}
			checkXCorr(t, "template", grads[0], dz, tol)
			checkXCorr(t, "search", grads[1], dx, tol)
			if d.name == "asymmetric" {
				for i, v := range [][]float32{z, x} {
					for _, g := range grads[i][len(v)-len(v)/d.b:] {
						if g != 0 {
							t.Fatal("gradient crossed batch rows")
						}
					}
					isolated := slices.Clone(handles)
					clear(v[:len(v)/d.b])
					isolated[i] = upload(v, [][]int{zs, xs}[i])
					other, err := EvalProgramOutput(gp, isolated, inputs, "scores")
					if err != nil || slices.Equal(got[:n/d.b], other[:n/d.b]) || !slices.Equal(got[n/d.b:], other[n/d.b:]) {
						t.Fatalf("input %d isolation: %v", i, err)
					}
				}
			}
		})
	}
}
