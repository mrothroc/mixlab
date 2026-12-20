//go:build mlx && cgo

package gpu

import (
	"slices"
	"testing"

	ir "github.com/mrothroc/mixlab/arch"
)

func TestEvalProgramOutputsStridedFeature(t *testing.T) {
	lockMLXThread(t)
	if !Available() {
		t.Skip("MLX backend not available")
	}
	p := ir.NewProgram(1)
	p.DeclareInput("x", ir.TensorFloat32, []int{2, 1, 2, 2})
	p.Slice("x", 1, 2, 1, 3, "channel")
	p.ScalarMul("channel", 2, "predictions")
	for _, name := range []string{"predictions", "channel"} {
		p.DeclareOutput(name, ir.TensorFloat32, []int{2, 1, 2, 1})
	}
	prog, err := LowerIRProgram(p)
	if err != nil {
		t.Fatal(err)
	}
	defer prog.Destroy()
	w, err := FromData([]float32{1}, 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer FreeHandle(w)
	inputs := []TensorInput{{Name: "x", DType: TensorFloat32, Shape: p.Inputs[0].Shape, Data: []float32{99, 1, 99, 2, 99, 3, 99, 4}}}
	out, err := EvalProgramOutputs(prog, []int64{w}, inputs, []string{"predictions", "channel"}, []int{4, 4})
	if err != nil || !slices.Equal(out["channel"], []float32{1, 2, 3, 4}) || !slices.Equal(out["predictions"], []float32{2, 4, 6, 8}) {
		t.Errorf("strided readback: %v, %v", out, err)
	}
	single, err := EvalProgramOutput(prog, []int64{w}, inputs, "channel")
	if err != nil || !slices.Equal(single, []float32{1, 2, 3, 4}) {
		t.Errorf("single strided readback: %v, %v", single, err)
	}
}

func TestEvalProgramOutputPrunesUnrequestedBranches(t *testing.T) {
	lockMLXThread(t)
	if !Available() {
		t.Skip("MLX backend not available")
	}
	prog := ir.NewProgram(1)
	prog.DeclareInput("x", ir.TensorFloat32, []int{2})
	prog.DeclareOutput("wanted", ir.TensorFloat32, []int{2})
	prog.ScalarMul("x", 2, "wanted")
	prog.MatMul("missing_input", "w0", "unused")

	gpuProg, err := LowerIRProgram(prog)
	if err != nil {
		t.Fatalf("LowerIRProgram: %v", err)
	}
	defer gpuProg.Destroy()
	dummy, err := FromData([]float32{1}, 1, 1)
	if err != nil {
		t.Fatalf("FromData: %v", err)
	}
	defer FreeHandle(dummy)

	got, err := EvalProgramOutput(gpuProg, []int64{dummy}, []TensorInput{
		{Name: "x", DType: TensorFloat32, Shape: []int{2}, Data: []float32{3, -4}},
	}, "wanted")
	if err != nil {
		t.Fatalf("EvalProgramOutput: %v", err)
	}
	if len(got) != 2 || got[0] != 6 || got[1] != -8 {
		t.Fatalf("wanted=%v, want [6 -8]", got)
	}
}

func TestEvalProgramOutputsPrunesUnrequestedBranches(t *testing.T) {
	lockMLXThread(t)
	if !Available() {
		t.Skip("MLX backend not available")
	}
	prog := ir.NewProgram(1)
	prog.DeclareInput("x", ir.TensorFloat32, []int{2})
	prog.DeclareOutput("a", ir.TensorFloat32, []int{2})
	prog.DeclareOutput("b", ir.TensorFloat32, []int{2})
	prog.ScalarMul("x", 2, "a")
	prog.ScalarMul("x", -1, "b")
	prog.MatMul("missing_input", "w0", "unused")

	gpuProg, err := LowerIRProgram(prog)
	if err != nil {
		t.Fatalf("LowerIRProgram: %v", err)
	}
	defer gpuProg.Destroy()
	dummy, err := FromData([]float32{1}, 1, 1)
	if err != nil {
		t.Fatalf("FromData: %v", err)
	}
	defer FreeHandle(dummy)

	outs, err := EvalProgramOutputs(gpuProg, []int64{dummy}, []TensorInput{
		{Name: "x", DType: TensorFloat32, Shape: []int{2}, Data: []float32{3, -4}},
	}, []string{"a", "b"}, []int{2, 2})
	if err != nil {
		t.Fatalf("EvalProgramOutputs: %v", err)
	}
	if got := outs["a"]; len(got) != 2 || got[0] != 6 || got[1] != -8 {
		t.Fatalf("a=%v, want [6 -8]", got)
	}
	if got := outs["b"]; len(got) != 2 || got[0] != -3 || got[1] != 4 {
		t.Fatalf("b=%v, want [-3 4]", got)
	}
}
