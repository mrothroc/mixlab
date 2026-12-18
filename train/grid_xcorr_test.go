package train

import (
	"reflect"
	"slices"
	"testing"

	"github.com/mrothroc/mixlab/arch"
)

const gridMatchingConv5 = "../examples/grid_matching_conv5.json"

func TestGridXCorrFullModelLayout(t *testing.T) {
	cfg, err := LoadArchConfig(gridMatchingConv5)
	if err != nil {
		t.Fatal(err)
	}
	base := referenceGridEncoder(t).Blocks[0]
	net := cfg.Blocks[0]
	if len(net.Weights) != len(base.Weights)+4 || !reflect.DeepEqual(net.Weights[:len(base.Weights)], base.Weights) ||
		len(net.Ops) != len(base.Ops)-2 || !reflect.DeepEqual(net.Ops[:len(net.Ops)-2], base.Ops[:len(base.Ops)-4]) {
		t.Fatal("expected the shared five-layer encoder followed by exactly two operations")
	}
	match, norm := net.Ops[len(net.Ops)-2], net.Ops[len(net.Ops)-1]
	if match.Op != "xcorr2d" || !slices.Equal(match.Inputs, []string{"zconv5", "xconv5"}) ||
		norm.Op != "spatial_batch_norm" || norm.Inputs[0] != match.Output || norm.Params["rate"] != 0.3 {
		t.Fatal(match, norm)
	}
	p, err := arch.BuildGridIRProgram(cfg, false)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(p.Outputs[0].Shape, []int{cfg.Training.BatchSize, 33, 33, 1}) {
		t.Fatal(p.Outputs)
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
	if len(shapes) != 30 || buffers != 2242 || f.ParamCount != 1949026 {
		t.Fatal(len(shapes), buffers, f)
	}
	t.Logf("parameters=%d running scalars=%d forward FLOPs=%d", f.ParamCount, buffers, f.ForwardFLOPs)
}
