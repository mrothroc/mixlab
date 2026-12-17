package arch

import (
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"testing"
)

func TestGridEncoderSpatial(t *testing.T) {
	shapes := map[string][]int{"x": {2, 7, 9, 4}, "w": {6, 2, 3, 2}, "b": {6}}
	pool := OpSpec{Op: "max_pool2d", Inputs: []string{"x"}, Params: map[string]any{"kernel": 3, "stride": 2}}
	if s, e := gridOpShape(pool, shapes, nil); e != nil || !reflect.DeepEqual(s, []int{2, 3, 4, 4}) {
		t.Fatal(s, e)
	}
	for _, k := range []int{0, 8} {
		pool.Params["kernel"] = k
		if _, e := gridOpShape(pool, shapes, nil); e == nil {
			t.Fatal(k)
		}
	}
	op := OpSpec{Op: "conv2d", Inputs: []string{"x", "w", "b"}, Params: map[string]any{"kernel": []int{2, 3}, "stride": []int{1, 2}, "groups": 2}}
	fan := map[string]int{}
	if s, e := gridOpShape(op, shapes, fan); e != nil || !reflect.DeepEqual(s, []int{2, 6, 4, 6}) || fan["w"] != 12 {
		t.Fatal(s, e, fan)
	}
	for _, bad := range []any{0, 1, 3, 4, 1.5, "bad"} {
		op.Params["groups"] = bad
		if _, e := gridOpShape(op, shapes, fan); e == nil {
			t.Fatal("accepted", bad)
		}
	}
	op.Params["groups"] = 2
	shapes["w"] = []int{5, 2, 3, 2}
	shapes["b"] = []int{5}
	if _, e := gridOpShape(op, shapes, fan); e == nil {
		t.Fatal("indivisible output channels")
	}
}

const encoderTestSpec = `{
"input_adapter":{"kind":"grid","channels":2,"height":4,"width":5,"paired_grid":{"channels":2,"height":2,"width":3}},
"dense_regression":{"output":"net.y","target_channels":1,"loss":"weighted_bce_logits"},
"blocks":[{"type":"custom","name":"net","weights":[
 {"name":"k","shape":["2","1","1","1"]},{"name":"bias","shape":["2"]},
 {"name":"gamma","shape":["2"]},{"name":"beta","shape":["2"]},
 {"name":"mu","shape":["2"]},{"name":"sigma","shape":["2"]},
 {"name":"readout","shape":["1","1","1","2"]}],
 "ops":[
 {"op":"conv2d","inputs":["x","k","bias"],"output":"a","params":{"kernel":1,"groups":2}},
 {"op":"spatial_batch_norm","inputs":["a","gamma","beta","mu","sigma"],"output":"na","params":{"rate":0.05}},
 {"op":"max_pool2d","inputs":["na"],"output":"px","params":{"kernel":3,"stride":1}},
 {"op":"conv2d","inputs":["z","k","bias"],"output":"b","params":{"kernel":1,"groups":2}},
 {"op":"spatial_batch_norm","inputs":["b","gamma","beta","mu","sigma"],"output":"nb","params":{"rate":0.05}},
 {"op":"add","inputs":["px","nb"],"output":"both"},
 {"op":"conv2d","inputs":["both","readout"],"output":"y","params":{"kernel":1}}
 ]}],
"training":{"objective":"dense_regression","batch_size":2,"optimizer":"adamw","steps":3}
}`

func TestGridEncoderSharedState(t *testing.T) {
	cfg, err := ParseArchConfig([]byte(encoderTestSpec), "shared")
	if err != nil {
		t.Fatal(err)
	}
	metas, err := CollectWeightShapesFromConfig(cfg)
	if err != nil || len(metas) != 7 {
		t.Fatal(metas, err)
	}
	for i, m := range metas {
		state := i == 4 || i == 5
		if m.IsBuffer != state || m.Frozen != state || m.InitZero != (i >= 3 && i <= 5) || m.InitOne != (i == 2) {
			t.Fatal(m)
		}
	}
	if n, _, e := ParameterCountsFromConfig(cfg); e != nil || n != 10 {
		t.Fatal(n, e)
	}
	// Both tied convolutions, both branch norms, pool, addition and readout.
	if f := EstimateFLOPs(cfg); f.ParamCount != 10 || f.ForwardFLOPs != 2*(20+6)*2*(2+9)+2*2*2+2*6*2*(8+1+2) {
		t.Fatal(f)
	}
	for _, train := range []bool{true, false} {
		p, e := BuildGridIRProgram(cfg, train)
		if e != nil {
			t.Fatal(e)
		}
		if len(p.Ops) == 0 || p.Contract == nil {
			t.Fatal("missing IR")
		}
		var norms, reducers int
		for _, op := range p.Ops {
			switch op.Code {
			case OpSpatialBatchNorm:
				norms++
				if train && (len(op.Inputs) != 6 || op.Inputs[5] != "grid_record_count" || len(op.Outputs) != 3) || !train && (len(op.Inputs) != 5 || len(op.Outputs) != 1) {
					t.Fatal(op)
				}
			case OpSpatialEMA:
				reducers++
				if !train || len(op.Inputs) != 6 || len(op.Outputs) != 2 || op.FloatParams[0] != .05 {
					t.Fatal(op)
				}
			}
		}
		if norms != 2 || train && reducers != 1 {
			t.Fatal(norms, reducers)
		}
	}
}

func TestGridEncoderInconsistentKernelGroups(t *testing.T) {
	// Both uses fit [2,1,1,1] independently. A shared declaration still
	// cannot be depthwise on x and dense on a one-channel z.
	raw := strings.Replace(encoderTestSpec, `"paired_grid":{"channels":2`, `"paired_grid":{"channels":1`, 1)
	raw = strings.Replace(raw, `"output":"b","params":{"kernel":1,"groups":2}`, `"output":"b","params":{"kernel":1}`, 1)
	if _, err := ParseArchConfig([]byte(raw), "groups"); err == nil || !strings.Contains(err.Error(), "group layouts") {
		t.Fatal(err)
	}
}

func TestGridEncoderStateRejections(t *testing.T) {
	for i, c := range [][2]string{
		{`"rate":0.05`, `"rate":"0.05"`},
		{`"inputs":["b","gamma"`, `"inputs":["px","gamma"`},
		{`"beta","mu","sigma"`, `"beta","sigma","mu"`},
		{`"beta","mu","sigma"`, `"beta","mu","mu"`},
		{`"beta","mu","sigma"`, `"beta","gamma","sigma"`},
		{`"rate":0.05`, `"rate":0.3`},
		{`"rate":0.05`, `"rate":0`},
		{`"rate":0.05`, `"rate":2`},
		{`"rate":0.05`, `"rate":0.05,"unbiased":true`},
		{`"name":"sigma","shape":["2"]`, `"name":"sigma","shape":["1"]`},
		{`"name":"sigma"`, `"name":"sigma","init":{"kind":"one"}`},
		{`"k","bias"`, `"k","mu"`},
		{`"gamma","beta","mu","sigma"`, `"bias","beta","mu","sigma"`},
		{`"name":"readout"`, `"name":"mu2","shape":["2"]},{"name":"readout"`},
	} {
		raw := strings.Replace(encoderTestSpec, c[0], c[1], 1)
		if strings.Contains(raw, "mu2") {
			raw = strings.Replace(raw, `"mu","sigma"`, `"mu2","sigma"`, 1)
		}
		if raw == encoderTestSpec || !json.Valid([]byte(raw)) {
			t.Fatal("bad fixture", i)
		}
		if _, e := ParseArchConfig([]byte(raw), fmt.Sprint(i)); e == nil {
			t.Error("accepted", i)
		}
	}
}

func TestGridEncoderStateBranchOwnership(t *testing.T) {
	// A second use after the join must not masquerade as the other tower.
	mixed := strings.Replace(encoderTestSpec, `{"op":"spatial_batch_norm","inputs":["b",`, `{"op":"add","inputs":["px","b"],"output":"join"},{"op":"spatial_batch_norm","inputs":["join",`, 1)
	if _, err := ParseArchConfig([]byte(mixed), "mixed"); err == nil {
		t.Fatal("accepted shared writer after join")
	}
	// Conversely, a single post-join observation is a valid independent norm.
	post := strings.Replace(encoderTestSpec, `{"name":"readout"`, `{"name":"g","shape":["2"]},{"name":"b2","shape":["2"]},{"name":"m","shape":["2"]},{"name":"s","shape":["2"]},{"name":"readout"`, 1)
	post = strings.Replace(post, `{"op":"conv2d","inputs":["both",`, `{"op":"spatial_batch_norm","inputs":["both","g","b2","m","s"],"output":"norm","params":{"rate":0.3}},{"op":"conv2d","inputs":["norm",`, 1)
	cfg, err := ParseArchConfig([]byte(post), "post")
	if err != nil {
		t.Fatal(err)
	}
	p, err := BuildGridIRProgram(cfg, true)
	if err != nil {
		t.Fatal(err)
	}
	for _, op := range p.Ops {
		if op.Code == OpSpatialEMA && len(op.Inputs) == 4 && op.FloatParams[0] == .3 {
			return
		}
	}
	t.Fatal("missing independent reducer")
}
