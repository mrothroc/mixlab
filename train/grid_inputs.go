package train

import (
	"fmt"

	"github.com/mrothroc/mixlab/arch"
	"github.com/mrothroc/mixlab/data"
	"github.com/mrothroc/mixlab/gpu"
)

func makeGridInputs(decls []arch.TensorDecl, b *data.GridBatch, checks ...arch.PolarInputCheck) ([]gpu.TensorInput, error) {
	if b == nil {
		return nil, fmt.Errorf("grid program requires a grid batch")
	}
	values := map[string][]float32{
		"grid": b.Inputs, "grid_targets": b.Targets, "grid_loss_mask": b.LossMask, "grid_vectors": b.Vectors,
		"grid_paired": b.PairedInputs, "grid_loss_weights": b.LossWeights,
	}
	if b.Geometry.Paired() {
		if b.Count <= 0 || b.Count > b.BatchSize {
			return nil, fmt.Errorf("invalid paired grid record count %d", b.Count)
		}
		values["grid_record_count"] = []float32{float32(b.Count)}
	}
	inputs := make([]gpu.TensorInput, 0, len(decls))
	for _, d := range decls {
		v, ok := values[d.Name]
		if !ok || len(v) != shapeProduct(d.Shape) {
			return nil, fmt.Errorf("grid input %q: got %d values, expected shape %v", d.Name, len(v), d.Shape)
		}
		inputs = append(inputs, gpu.TensorInput{Name: d.Name, DType: gpu.TensorFloat32, Shape: d.Shape, Data: v})
	}
	for _, check := range checks {
		for _, d := range decls {
			if d.Name == check.Input && len(d.Shape) == 2 {
				if err := check.Validate(values[d.Name], d.Shape[1], b.IDs); err != nil {
					return nil, err
				}
			}
		}
	}
	return inputs, nil
}
