package arch

import (
	"encoding/json"
	"reflect"
	"slices"
	"strings"
	"testing"
)

const pairedGridConfig = `{
 "input_adapter":{"kind":"grid","channels":1,"height":4,"width":5,"paired_grid":{"channels":1,"height":2,"width":3}},
 "dense_regression":{"output":"net.out","target_channels":1,"loss":"weighted_bce_logits"},
 "blocks":[{"type":"custom","name":"net","weights":[{"name":"kernel","shape":["1","3","3","1"]}],
 "ops":[{"op":"conv2d","inputs":["x","kernel"],"output":"crop","params":{"kernel":3}},
 {"op":"add","inputs":["crop","z"],"output":"out"}]}],
 "training":{"objective":"dense_regression","batch_size":2,"optimizer":"adamw","steps":3}
}`

func TestPairedGridProgram(t *testing.T) {
	cfg, err := ParseArchConfig([]byte(pairedGridConfig), "pair")
	if err != nil {
		t.Fatal(err)
	}
	raw, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	cfg, err = ParseArchConfig(raw, "roundtrip")
	if err != nil {
		t.Fatal(err)
	}
	for _, sup := range []bool{false, true} {
		p, err := BuildGridIRProgram(cfg, sup)
		if err != nil {
			t.Fatal(err)
		}
		want := map[string][]int{"grid": {2, 4, 5, 1}, "grid_paired": {2, 2, 3, 1}}
		if sup {
			want["grid_targets"] = []int{2, 2, 3, 1}
			want["grid_loss_weights"] = want["grid_targets"]
			want["grid_record_count"] = []int{1}
		}
		for _, d := range p.Inputs {
			if !slices.Equal(d.Shape, want[d.Name]) || d.DType != TensorFloat32 {
				t.Fatalf("unexpected input: %+v", d)
			}
			delete(want, d.Name)
		}
		if len(want) != 0 || p.Outputs[0].Name != "predictions" || !slices.Equal(p.Outputs[0].Shape, []int{2, 2, 3, 1}) {
			t.Fatal(want, p.Outputs)
		}
		softplus := false
		for _, op := range p.Ops {
			softplus = softplus || op.Code == OpSoftplus
		}
		if softplus != sup {
			t.Fatalf("softplus=%v supervised=%v", softplus, sup)
		}
		found := false
		for _, repr := range p.Contract.Representations {
			if repr.Binding == "grid_paired" {
				found = repr.Meaning == "paired_input_grid_nhwc"
			}
		}
		if !found {
			t.Fatal("missing paired contract")
		}
	}
	if n, _, err := ParameterCountsFromConfig(cfg); err != nil || n != 9 {
		t.Fatal(n, err)
	}
	if flops := EstimateFLOPs(cfg).ForwardFLOPs; flops != 228 {
		t.Fatal(flops)
	}
	if ctx, err := GridConvolutionDiagnostics(cfg); err != nil || len(ctx) != 1 {
		t.Fatal(ctx, err)
	}
}

func TestPairedGridRejections(t *testing.T) {
	for _, tc := range []struct{ from, to string }{
		{"weighted_bce_logits", "other"}, {"weighted_bce_logits", "masked_mse"},
		{`"height":2`, `"height":0`}, {`"width":3`, `"width":2147483647`},
		{`"target_channels":1`, `"target_channels":2`}, {`"target_channels":1`, `"target_channels":1,"metric_scale":2`},
		{`"crop","z"`, `"crop","crop"`}, {`"crop","z"`, `"z","z"`},
		{`"name":"kernel"`, `"name":"z"`}, {`"output":"out"`, `"output":"z"`},
		{`"paired_grid":`, `"vector_dim":1,"paired_grid":`},
		{`"steps":3`, `"steps":3,"grid_augmentation":{"dihedral":true}`},
		{`"paired_grid":{"channels":1,"height":2,"width":3}`, `"vector_dim":0`},
		{`"output":"out"`, `"output":"z1"},{"op":"reshape","inputs":["z1"],"params":{"shape":["B","6"]},"output":"out"`},
		{`"output":"out"`, `"output":"z1"},{"op":"transpose","inputs":["z1"],"params":{"axes":[1,0,2,3]},"output":"out"`},
	} {
		raw := strings.Replace(pairedGridConfig, tc.from, tc.to, 1)
		if raw == pairedGridConfig || !json.Valid([]byte(raw)) {
			t.Fatal("fixture", tc)
		}
		if _, err := ParseArchConfig([]byte(raw), "bad"); err == nil {
			t.Error("accepted", tc)
		}
	}
}

func TestPairedGridBindingIsolation(t *testing.T) {
	build := func(raw string) *Program {
		t.Helper()
		cfg, err := ParseArchConfig([]byte(raw), "bindings")
		if err != nil {
			t.Fatal(err)
		}
		p, err := BuildGridIRProgram(cfg, true)
		if err != nil {
			t.Fatal(err)
		}
		return p
	}
	detach := strings.Replace(pairedGridConfig, `{"op":"add","inputs":["crop","z"]`, `{"op":"stop_gradient","inputs":["z"],"output":"fixed"},
	{"op":"add","inputs":["crop","fixed"]`, 1)
	p := build(detach)
	if edges := p.Contract.DetachedEdges; len(edges) != 1 || edges[0].Input != "grid_paired" {
		t.Fatal(edges)
	}

	const legacy = `{
	"input_adapter":{"kind":"grid","channels":1,"height":2,"width":3},
	"dense_regression":{"output":"net.out","target_channels":1},
	"blocks":[{"type":"custom","name":"net","weights":[{"name":"w","shape":["B","IH","IW","C"]}],
	"ops":[{"op":"add","inputs":["x","w"],"output":"z"},{"op":"relu","inputs":["z"],"output":"out"}]}],
	"training":{"objective":"dense_regression","batch_size":2,"optimizer":"adamw","steps":3}}`
	before := build(legacy)
	explicit := build(strings.Replace(legacy, `"target_channels":1`, `"target_channels":1,"loss":"masked_mse"`, 1))
	if !reflect.DeepEqual(before, explicit) {
		t.Fatal("explicit masked_mse changed the default graph")
	}
	if len(before.Inputs) != 3 || before.Inputs[0].Name != "grid" || before.Inputs[1].Name != "grid_targets" || before.Inputs[2].Name != "grid_loss_mask" {
		t.Fatal("changed single-grid inputs", before.Inputs)
	}
}
