package arch

import (
	"reflect"
	"slices"
	"strings"
	"testing"
)

func TestGridFeaturePredictionContract(t *testing.T) {
	for _, tc := range []struct {
		model string
		names []string
		hwc   [][]int
	}{
		{"grid_matching_tiny", []string{"net.zrelu1", "net.xrelu1", "net.response"}, [][]int{{5, 6, 4}, {11, 14, 4}, {7, 9, 1}}},
		{"grid_matching_conv5", []string{"net.zconv5", "net.xconv5"}, [][]int{{17, 17, 32}, {49, 49, 32}}},
		{"grid_regression_tiny", []string{"network.prediction"}, [][]int{{8, 8, 1}}},
	} {
		t.Run(tc.model, func(t *testing.T) {
			cfg, err := LoadArchConfig("../examples/" + tc.model + ".json")
			if err != nil {
				t.Fatal(err)
			}
			base, err := BuildGridIRProgram(cfg, false)
			if err != nil {
				t.Fatal(err)
			}
			off, err := BuildGridPredictionProgram(cfg, nil)
			if err != nil || !reflect.DeepEqual(base, off) {
				t.Fatalf("default prediction graph changed: %v", err)
			}
			p, err := BuildGridPredictionProgram(cfg, tc.names)
			if err != nil {
				t.Fatal(err)
			}
			if len(p.Outputs) != 1+len(tc.names) || !reflect.DeepEqual(p.Outputs[0], base.Outputs[0]) ||
				p.NumWeights != base.NumWeights || !reflect.DeepEqual(p.Ops, base.Ops) ||
				!reflect.DeepEqual(p.Inputs, base.Inputs) || p.Contract.SelectedOutput != base.Contract.SelectedOutput {
				t.Fatal("feature readout must not change prediction, weights, inputs or ops")
			}
			if err := ValidateProgramContract(p, p.Contract); err != nil {
				t.Fatal(err)
			}
			for i, d := range p.Outputs[1:] {
				want := append([]int{cfg.Training.BatchSize}, tc.hwc[i]...)
				_, local, _ := strings.Cut(tc.names[i], ".")
				if d.DType != TensorFloat32 || !slices.Equal(d.Shape, want) || !strings.HasSuffix(d.Name, "_"+local) {
					t.Errorf("%s: got %+v, want %v", tc.names[i], d, want)
				}
				if !slices.ContainsFunc(p.Contract.Representations, func(r ContractRepresentation) bool {
					return r.Binding == d.Name && r.Direction == "output" && slices.Equal(r.Tensor.Shape, want)
				}) {
					t.Errorf("missing feature in output contract: %s", d.Name)
				}
			}
		})
	}
}

func TestGridFeatureRejectInvalidSelections(t *testing.T) {
	cfg := gridTestConfig(t)
	transpose := func(input, out string) OpSpec {
		return OpSpec{Op: "transpose", Inputs: []string{input}, Output: out, Params: map[string]any{"axes": []any{0., 2., 1., 3.}}}
	}
	cfg.Blocks[0].Ops = append(cfg.Blocks[0].Ops,
		transpose("prediction", "swapped"), transpose("swapped", "restored"),
		OpSpec{Op: "relu", Inputs: []string{"prediction"}, Output: "unused"})
	cfg.DenseRegression.Output = "network.restored"
	if _, err := BuildGridPredictionProgram(cfg, []string{"network.restored"}); err != nil {
		t.Fatal(err)
	}
	for _, names := range [][]string{
		{""}, {"network.x"}, {"network.conv.weight"}, {"network.unused"},
		{"prediction"}, {"other.prediction"}, {"network.unknown"}, {"network.swapped"},
		{"network.prediction", "network.prediction"},
	} {
		if _, err := BuildGridPredictionProgram(cfg, names); err == nil || !strings.Contains(err.Error(), "feature") {
			t.Errorf("selection %q: %v", names, err)
		}
	}
	cfg, err := LoadArchConfig("../examples/grid_matching_tiny.json")
	if err != nil {
		t.Fatal(err)
	}
	cfg.Blocks[0].Ops = append(cfg.Blocks[0].Ops, OpSpec{
		Op: "slice", Inputs: []string{"xrelu1"}, Output: "unpaired",
		Params: map[string]any{"axis": 3, "start": 0, "end": 1, "step": 1},
	})
	cfg.DenseRegression.Output = "net.unpaired"
	if _, err := BuildGridPredictionProgram(cfg, []string{"net.zrelu1"}); err == nil || !strings.Contains(err.Error(), "both x and z") {
		t.Fatalf("secondary readout must not make an invalid paired output legal: %v", err)
	}
}
