package arch

import (
	"slices"
	"strings"
	"testing"
)

const gridXCorrConfig = `{
"input_adapter":{"kind":"grid","channels":3,"height":5,"width":7,"paired_grid":{"channels":3,"height":2,"width":4}},
"dense_regression":{"output":"net.y","target_channels":1,"loss":"weighted_bce_logits"},
"blocks":[{"type":"custom","name":"net","weights":[{"name":"gain","shape":["1","1","1","1"],"init":{"kind":"one"}}],"ops":[
 {"op":"xcorr2d","inputs":["z","x"],"output":"response"},
 {"op":"conv2d","inputs":["response","gain"],"params":{"kernel":1},"output":"y"}
]}],
"training":{"objective":"dense_regression","batch_size":2,"steps":2,"optimizer":"adamw"}
}`

func TestGridXCorrContract(t *testing.T) {
	cfg, err := ParseArchConfig([]byte(gridXCorrConfig), "match")
	if err != nil {
		t.Fatal(err)
	}
	for _, supervised := range []bool{false, true} {
		p, err := BuildGridIRProgram(cfg, supervised)
		if err != nil {
			t.Fatal(err)
		}
		if p.NumWeights != 1 || !slices.Equal(p.Outputs[0].Shape, []int{2, 4, 4, 1}) || p.Outputs[0].DType != TensorFloat32 {
			t.Fatal(p.Outputs, p.NumWeights)
		}
		op := p.Ops[0]
		if op.Code != opNameToCode["xcorr2d"] || !slices.Equal(op.Inputs, []string{"grid_paired", "grid"}) || len(op.IntParams)+len(op.FloatParams) != 0 {
			t.Fatal(op)
		}
	}
	if est := EstimateFLOPs(cfg); est.ParamCount != 1 || est.ForwardFLOPs != 2*4*4*(2*2*4*3+2) {
		t.Fatal(est)
	}
}

func TestGridXCorrGeometry(t *testing.T) {
	op := OpSpec{Op: "xcorr2d", Inputs: []string{"z", "x"}}
	for _, tc := range []struct{ z, x, want []int }{
		{[]int{3, 1, 1, 4}, []int{3, 7, 2, 4}, []int{3, 7, 2, 1}},
		{[]int{1, 3, 2, 1}, []int{1, 3, 2, 1}, []int{1, 1, 1, 1}},
		{[]int{8, 17, 17, 32}, []int{8, 49, 49, 32}, []int{8, 33, 33, 1}},
		{[]int{2, 3, 4}, []int{2, 5, 5, 4}, nil},
		{[]int{2, 3, 4, 1}, []int{2, 5, 5}, nil},
		{[]int{1, 2, 2, 1}, []int{2, 3, 3, 1}, nil},
		{[]int{2, 2, 2, 3}, []int{2, 3, 3, 1}, nil},
		{[]int{2, 2, 4, 1}, []int{2, 3, 3, 1}, nil},
		{[]int{2, 4, 2, 1}, []int{2, 3, 3, 1}, nil},
		{[]int{2, 0, 2, 1}, []int{2, 3, 3, 1}, nil},
		{[]int{2, 1, 1, 1}, []int{2, 65536, 65536, 1}, nil},
	} {
		got, err := gridOpShape(op, map[string][]int{"z": tc.z, "x": tc.x}, nil)
		if (err != nil) != (tc.want == nil) || !slices.Equal(got, tc.want) {
			t.Fatalf("z=%v x=%v got %v %v", tc.z, tc.x, got, err)
		}
	}
}

func TestGridXCorrRejectsInvalidInputs(t *testing.T) {
	for _, change := range [][2]string{
		{`"inputs":["z","x"]`, `"inputs":["z"]`},
		{`"inputs":["z","x"]`, `"inputs":["z","x","gain"]`},
		{`"output":"response"`, `"output":"response","params":{"padding":1}`},
		{`"height":2,"width":4`, `"height":6,"width":4`},
		{`"height":2,"width":4`, `"height":2,"width":8`},
	} {
		raw := strings.Replace(gridXCorrConfig, change[0], change[1], 1)
		if _, e := ParseArchConfig([]byte(raw), "invalid"); e == nil || !strings.Contains(e.Error(), "xcorr2d") {
			t.Fatal(change, e)
		}
	}
	// Shape alone cannot catch reversed roles when both inputs have the same size.
	equal := strings.Replace(gridXCorrConfig, `"height":2,"width":4`, `"height":5,"width":7`, 1)
	merged := strings.Replace(equal, `{"op":"xcorr2d","inputs":["z","x"]`,
		`{"op":"add","inputs":["x","z"],"output":"merged"},
		 {"op":"xcorr2d","inputs":["merged","x"]`, 1)
	if _, e := ParseArchConfig([]byte(merged), "merged"); e == nil || !strings.Contains(e.Error(), "xcorr2d") {
		t.Fatal("expected rejection of mixed template provenance", e)
	}
	for _, inputs := range []string{`"x","z"`, `"z","z"`, `"x","x"`} {
		raw := strings.Replace(equal, `"z","x"`, inputs, 1)
		if _, e := ParseArchConfig([]byte(raw), "roles"); e == nil || !strings.Contains(e.Error(), "xcorr2d") {
			t.Fatal(inputs, e)
		}
	}
}

func TestGridXCorrRequiresPairedGrid(t *testing.T) {
	raw := strings.NewReplacer(
		`,"paired_grid":{"channels":3,"height":2,"width":4}`, "",
		`,"loss":"weighted_bce_logits"`, "",
		`"batch_size":2`, `"batch_size":1`,
		`"channels":3`, `"channels":1`,
		`"inputs":["z","x"]`, `"inputs":["gain","x"]`,
	).Replace(gridXCorrConfig)
	if _, e := ParseArchConfig([]byte(raw), "unpaired"); e == nil || !strings.Contains(e.Error(), "xcorr2d requires a paired grid") {
		t.Fatal("expected rejection outside paired grids", e)
	}
}
