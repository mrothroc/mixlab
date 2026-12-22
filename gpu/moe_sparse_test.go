//go:build mlx && cgo && (darwin || linux)

package gpu

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	ir "github.com/mrothroc/mixlab/arch"
)

type moeCase struct {
	n, d, f, e, k, kind, act int
	tied                     bool
}

// Make x a transposed weight so the test also exercises the input VJP
// on a strided view. Zero router weights force ties and idle experts.
func (c moeCase) run(t *testing.T, path string, poison bool) [][]float32 {
	t.Helper()
	t.Setenv("MIXLAB_MOE_PATH", path)
	rng := rand.New(rand.NewSource(41))
	var handles []int64
	var names []string
	defer func() {
		for _, h := range handles {
			FreeHandle(h)
		}
	}()
	add := func(rows, cols int) {
		data := make([]float32, rows*cols)
		for i := range data {
			data[i] = float32(rng.NormFloat64() * 0.12)
		}
		if len(handles) == 1 && c.tied {
			clear(data)
		}
		if poison && len(handles) == 2+(c.e-1)*3 {
			data[0] = float32(math.NaN())
		}
		h, err := FromDataShape(data, []int{rows, cols})
		if err != nil {
			t.Fatal(err)
		}
		names = append(names, weightNameForTest(len(handles)))
		handles = append(handles, h)
	}
	add(c.d, c.n)
	add(c.d, c.e)
	for i := 0; i < c.e; i++ {
		if c.kind != 2 {
			add(c.d, c.f)
		}
		add(c.d, c.f)
		add(c.f, c.d)
	}
	p := ir.NewProgram(len(handles))
	p.DeclareInput("targets", ir.TensorInt32, []int{c.n})
	p.Transpose(names[0], []int{1, 0}, "x")
	names[0] = "x"
	p.MoEFeedForward(names, "delta", "aux", "entropy", 1, c.n, c.d, c.e, c.k, c.kind, c.f, c.act, 0.1)
	p.CrossEntropy("delta", "targets", "ce")
	p.ScalarMul("aux", 0.03, "weighted")
	p.Add("ce", "weighted", "loss")
	p.DeclareOutput("delta", ir.TensorFloat32, []int{c.n, c.d})
	for _, name := range []string{"aux", "entropy", "loss"} {
		p.DeclareOutput(name, ir.TensorFloat32, []int{1})
	}
	native, err := LowerIRProgram(p)
	if err != nil {
		t.Fatal(err)
	}
	defer native.Destroy()
	inputs := []TensorInput{{Name: "targets", DType: TensorInt32, Shape: []int{c.n}, Data: make([]int32, c.n)}}
	var result [][]float32
	for _, name := range []string{"delta", "aux", "entropy"} {
		values, err := EvalProgramOutput(native, handles, inputs, name)
		if err != nil {
			t.Fatal(err)
		}
		result = append(result, values)
	}
	if poison {
		return result
	}
	loss, grads, err := EvalProgramGradientsForOutput(native, handles, inputs, "loss")
	if err != nil {
		t.Fatal(err)
	}
	if len(grads) != len(handles) {
		t.Fatalf("got %d gradients for %d weights", len(grads), len(handles))
	}
	if maxAbsFloat32(grads[0]) == 0 || (!c.tied && maxAbsFloat32(grads[1]) == 0) || (c.tied && maxAbsFloat32(grads[2]) == 0) {
		t.Fatal("missing gradient signal")
	}
	if c.tied {
		perExpert := (len(grads) - 2) / c.e
		for i, grad := range grads[2+c.k*perExpert:] {
			if maxAbsFloat32(grad) != 0 {
				t.Fatalf("unused matrix %d should have zero gradient", i)
			}
		}
	}
	return append(append(result, []float32{loss}), grads...)
}

func TestMoESparseParity(t *testing.T) {
	if !runInStrictFP32Process(t) {
		return
	}
	lockMLXThread(t)
	if !Available() {
		t.Skip("MLX unavailable")
	}
	for _, c := range []moeCase{
		{128, 128, 256, 16, 2, 0, 0, false},
		{128, 128, 256, 8, 2, 0, 0, false}, {512, 128, 256, 16, 2, 0, 0, false},
		{17, 16, 32, 4, 1, 0, 0, true}, {17, 16, 32, 4, 2, 1, 0, true},
		{17, 16, 32, 4, 4, 2, 0, false}, {17, 16, 32, 4, 2, 2, 1, false},
		{17, 16, 32, 4, 2, 2, 2, false}, {17, 16, 32, 4, 2, 2, 3, false},
	} {
		t.Run(fmt.Sprint(c), func(t *testing.T) {
			lockMLXThread(t)
			want, got := c.run(t, "dense", false), c.run(t, "sorted", false)
			for i, ref := range want {
				if len(ref) != len(got[i]) {
					t.Fatalf("output %d shape mismatch", i)
				}
				for j, x := range ref {
					if math.IsInf(float64(x), 0) || !(math.Abs(float64(got[i][j]-x)) <= 2e-5+2e-4*math.Abs(float64(x))) {
						t.Fatalf("output %d element %d: sorted %g, dense %g", i, j, got[i][j], x)
					}
				}
			}
		})
	}
}

func TestMoESparseSkipsIdleExpert(t *testing.T) {
	if !runInStrictFP32Process(t) {
		return
	}
	lockMLXThread(t)
	if !Available() {
		t.Skip("MLX unavailable")
	}
	c := moeCase{128, 128, 256, 8, 2, 0, 0, true}
	if !math.IsNaN(float64(c.run(t, "dense", true)[0][0])) {
		t.Fatal("negative control did not exercise idle expert")
	}
	if math.IsNaN(float64(c.run(t, "sorted", true)[0][0])) {
		t.Fatal("idle expert evaluated in sorted path")
	}
	outsideProbe := moeCase{513, 16, 32, 4, 2, 0, 0, true}
	if !math.IsNaN(float64(outsideProbe.run(t, "sorted", true)[0][0])) {
		t.Fatal("diagnostic override bypassed route bounds")
	}
	for _, candidate := range []moeCase{
		{128, 128, 256, 16, 2, 0, 0, true},
		{512, 128, 256, 16, 2, 0, 0, true},
		c,
		{128, 128, 256, 4, 1, 0, 0, true},
	} {
		gotSparse := !math.IsNaN(float64(candidate.run(t, "auto", true)[0][0]))
		wantSparse := (DeviceName() == "Apple M1 Max" || DeviceName() == "NVIDIA GeForce RTX 4090") && candidate.e == 16
		if gotSparse != wantSparse {
			t.Fatalf("auto %v: sparse=%t want %t", candidate, gotSparse, wantSparse)
		}
	}
}
