package arch

import "fmt"

// All consumers of graph geometry start with the same declared image axes.
func gridInputShapes(cfg *ArchConfig) map[string][]int {
	i, b := cfg.InputAdapter, cfg.Training.BatchSize
	shapes := map[string][]int{"x": {b, i.Height, i.Width, i.Channels}}
	if z := i.PairedGrid; z != nil {
		shapes["z"] = []int{b, z.Height, z.Width, z.Channels}
	}
	if i.VectorDim > 0 {
		shapes["v"] = []int{b, i.VectorDim}
	}
	return shapes
}

func gridXCorrShape(op OpSpec, inputs [][]int) ([]int, error) {
	if len(inputs) != 2 || len(op.Params) != 0 || len(inputs[0]) != 4 || len(inputs[1]) != 4 {
		return nil, fmt.Errorf("xcorr2d requires two NHWC features (template, search) and no parameters")
	}
	for _, s := range inputs {
		if _, err := gridSize(s); err != nil {
			return nil, fmt.Errorf("xcorr2d: %w", err)
		}
	}
	z, x := inputs[0], inputs[1]
	if z[0] != x[0] || z[3] != x[3] {
		return nil, fmt.Errorf("xcorr2d requires matching batch and channels, got %v and %v", z, x)
	}
	if z[1] > x[1] || z[2] > x[2] {
		return nil, fmt.Errorf("xcorr2d template %v must fit search %v", z, x)
	}
	return []int{x[0], x[1] - z[1] + 1, x[2] - z[2] + 1, 1}, nil
}

// Keep branch identity even when the two images have identical dimensions.
// A merge carries both bits and cannot stand in for an individual tower.
func pairedGridSources(p *Program) (map[string]int, error) {
	const x, z = 1, 2
	sources := map[string]int{"grid": x, "grid_paired": z}
	for _, op := range p.Ops {
		if op.Code == OpXCorr2D && (sources[op.Inputs[0]] != z || sources[op.Inputs[1]] != x) {
			return nil, fmt.Errorf("xcorr2d expects a template from z followed by a search feature from x, before any branch merge")
		}
		source := 0
		for _, in := range op.Inputs {
			source |= sources[in]
		}
		for _, out := range op.Outputs {
			sources[out] = source
		}
	}
	return sources, nil
}

func validateGridLoss(cfg *ArchConfig, shapes map[string][]int) error {
	i, task := cfg.InputAdapter, cfg.DenseRegression
	for name, s := range shapes {
		if _, err := gridSize(s); err != nil {
			return fmt.Errorf("grid input %s: %w", name, err)
		}
	}
	switch task.Loss {
	case "", "masked_mse":
		if i.PairedGrid != nil {
			return fmt.Errorf("paired_grid requires dense_regression.loss=%s", GridWeightedBCE)
		}
	case GridWeightedBCE:
		if i.PairedGrid == nil || task.TargetChannels != 1 || task.MetricScale != nil {
			return fmt.Errorf("%s requires paired_grid, target_channels=1 and no metric_scale", GridWeightedBCE)
		}
		if i.VectorDim != 0 || i.VectorPoints != nil || (cfg.Training.GridAugmentation != nil && cfg.Training.GridAugmentation.Dihedral) {
			return fmt.Errorf("paired_grid does not support vectors or dihedral augmentation")
		}
	default:
		return fmt.Errorf("unsupported dense_regression.loss %q", task.Loss)
	}
	return nil
}

// Do not let a spatial operation mix records (including padded rows) into
// another pair's score. gridOpShape already validated the parameter types.
func validatePairedGridOp(op OpSpec, weights []WeightSpec) error {
	switch op.Op {
	case "transpose":
		axis, _ := gridInteger(op.Params["axes"].([]interface{})[0])
		if axis != 0 {
			return fmt.Errorf("paired_grid transpose must preserve the batch axis")
		}
	case "slice":
		axis, _ := gridInteger(op.Params["axis"])
		if axis == 0 {
			return fmt.Errorf("paired_grid cannot slice the batch axis")
		}
	case "conv2d", "conv_transpose2d":
		for _, w := range weights {
			if w.Name == op.Inputs[1] {
				return nil
			}
		}
		return fmt.Errorf("paired_grid convolutions require a declared kernel weight")
	}
	return nil
}

// Use the existing logaddexp-backed softplus, not the RTD op that converts
// weights to bits. Sum pixels before averaging over real (not padded) rows.
func emitGridWeightedBCE(p *Program, shape []int) {
	p.DeclareInput("grid_targets", TensorFloat32, shape)
	p.DeclareInput("grid_loss_weights", TensorFloat32, shape)
	p.DeclareInput("grid_record_count", TensorFloat32, []int{1})
	p.GreaterThanScalar("grid_targets", 0, "grid_positive")
	p.ScalarMul("predictions", -1, "grid_negative_logits")
	p.Where("grid_positive", "grid_negative_logits", "predictions", "grid_signed_logits")
	p.Softplus("grid_signed_logits", "grid_bce")
	p.Mul("grid_bce", "grid_loss_weights", "grid_weighted_bce")
	n := shape[0] * shape[1] * shape[2]
	p.Reshape("grid_weighted_bce", []int{n}, "grid_errors_flat")
	p.MeanAxis("grid_errors_flat", 0, "grid_error_mean")
	p.ScalarMul("grid_error_mean", float32(n), "grid_loss_sum")
	// MLX grad requires a rank-zero loss. A [1] divisor would broadcast
	// the reduced numerator back to a vector.
	p.MeanAxis("grid_record_count", 0, "grid_real_rows")
	p.Div("grid_loss_sum", "grid_real_rows", "loss")
	p.DeclareOutput("loss", TensorFloat32, []int{1})
}
