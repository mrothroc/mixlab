package train

import (
	"encoding/json"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/mrothroc/mixlab/arch"
)

// A shape/adjoint fixture, not a matching layer. The readout adds a crop of
// x to z and selects one channel, so it adds no parameters to the encoder.
func referenceGridEncoder(t *testing.T) *ArchConfig {
	t.Helper()
	var weights []arch.WeightSpec
	var ops []arch.OpSpec
	weight := func(name string, dims ...int) {
		w := arch.WeightSpec{Name: name}
		for _, d := range dims {
			w.Shape = append(w.Shape, strconv.Itoa(d))
		}
		if len(dims) == 4 {
			w.Init = &arch.CustomWeightInit{Kind: "pytorch_conv_uniform"}
		}
		weights = append(weights, w)
	}
	emit := func(op, out string, params map[string]any, inputs ...string) string {
		ops = append(ops, arch.OpSpec{Op: op, Output: out, Params: params, Inputs: inputs})
		return out
	}
	x, z := "x", "z"
	cin := 3
	for i, s := range []struct{ channels, kernel, stride, groups, pool int }{
		{96, 11, 2, 1, 2}, {256, 5, 1, 2, 1}, {384, 3, 1, 1, 0}, {384, 3, 1, 2, 0}, {32, 3, 1, 2, 0},
	} {
		n := strconv.Itoa(i + 1)
		weight("k"+n, s.channels, s.kernel, s.kernel, cin/s.groups)
		weight("b"+n, s.channels)
		if i < 4 {
			for _, key := range []string{"gain", "offset", "mean", "sigma"} {
				weight(key+n, s.channels)
			}
		}
		branch := func(id, in string) string {
			v := emit("conv2d", id+"conv"+n, map[string]any{"kernel": s.kernel, "stride": s.stride, "groups": s.groups}, in, "k"+n, "b"+n)
			if i < 4 {
				v = emit("spatial_batch_norm", id+"bn"+n, nil, v, "gain"+n, "offset"+n, "mean"+n, "sigma"+n)
				v = emit("relu", id+"relu"+n, nil, v)
			}
			if s.pool != 0 {
				v = emit("max_pool2d", id+"pool"+n, map[string]any{"kernel": 3, "stride": s.pool}, v)
			}
			return v
		}
		x, z = branch("x", x), branch("z", z)
		cin = s.channels
	}
	for axis := 1; axis <= 2; axis++ {
		x = emit("slice", fmt.Sprintf("crop%d", axis), map[string]any{"axis": axis, "start": 16, "end": 33, "step": 1}, x)
	}
	emit("add", "pair", nil, x, z)
	emit("slice", "y", map[string]any{"axis": 3, "start": 0, "end": 1, "step": 1}, "pair")
	raw, err := json.Marshal(map[string]any{
		"input_adapter":    map[string]any{"kind": "grid", "height": 255, "width": 255, "channels": 3, "paired_grid": map[string]int{"height": 127, "width": 127, "channels": 3}},
		"dense_regression": map[string]any{"output": "net.y", "target_channels": 1, "loss": "weighted_bce_logits"},
		"blocks":           []any{map[string]any{"type": "custom", "name": "net", "weights": weights, "ops": ops}},
		"training":         map[string]any{"objective": "dense_regression", "batch_size": 1, "steps": 2, "optimizer": "adamw"},
	})
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := arch.ParseArchConfig(raw, "encoder")
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

func TestGridEncoderReferenceGeometry(t *testing.T) {
	cfg := referenceGridEncoder(t)
	p, err := arch.BuildGridIRProgram(cfg, true)
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range []struct {
		layer   string
		x, z, c int
	}{
		{"conv1", 123, 59, 96}, {"pool1", 61, 29, 96}, {"conv2", 57, 25, 256}, {"pool2", 55, 23, 256},
		{"conv3", 53, 21, 384}, {"conv4", 51, 19, 384}, {"conv5", 49, 17, 32},
	} {
		for tower, d := range map[string]int{"x": s.x, "z": s.z} {
			var got []int
			for _, rep := range p.Contract.Representations {
				if strings.HasSuffix(rep.Binding, "_"+tower+s.layer) {
					got = rep.Tensor.Shape
				}
			}
			if !slices.Equal(got, []int{1, d, d, s.c}) {
				t.Fatal(tower, s.layer, got)
			}
		}
	}
	shapes, err := computeWeightShapes(cfg)
	if err != nil {
		t.Fatal(err)
	}
	buffers := 0
	for _, s := range shapes {
		if s.IsBuffer {
			buffers += shapeProduct(s.Shape)
		}
	}
	f := arch.EstimateFLOPs(cfg)
	if len(shapes) != 26 || buffers != 2240 || f.ParamCount != 1949024 {
		t.Fatal(len(shapes), buffers, f)
	}
	t.Logf("encoder parameters=%d running scalars=%d forward FLOPs including test readout=%d", f.ParamCount, buffers, f.ForwardFLOPs)
}

func TestGridEncoderSharedMuonLayout(t *testing.T) {
	cfg := referenceGridEncoder(t)
	cfg.Training.Optimizer = "muon"
	report, _ := optimizerReportForTest(t, cfg, nil)
	if report.BufferTensors != 8 || len(report.Tensors) != 26 {
		t.Fatal(report.BufferTensors, len(report.Tensors))
	}
	var matrices [][]int
	for _, tensor := range report.Tensors {
		switch {
		case tensor.Buffer:
			if !tensor.Frozen || tensor.GroupIndex != nil {
				t.Fatal(tensor)
			}
		case tensor.Group == "matrix":
			matrices = append(matrices, tensor.MuonMatrixShape)
		case tensor.Group != "scalar":
			t.Fatal(tensor)
		}
	}
	want := [][]int{{96, 11 * 11 * 3}, {256, 5 * 5 * 48}, {384, 3 * 3 * 256}, {384, 3 * 3 * 192}, {32, 3 * 3 * 192}}
	if !slices.EqualFunc(matrices, want, slices.Equal[[]int]) {
		t.Fatal(matrices)
	}
}
