package arch

import "fmt"

// attachGridContract consumes the shape/reachability analysis already performed
// by buildGridGraph. It never calls another builder or reinterprets op shapes.
func attachGridContract(p *Program, cfg *ArchConfig, metas []WeightMeta, shapes map[string][]int, bindings map[string]string, needed map[string]bool, prefix, selected string) error {
	b := baseBlockContract(cfg.Blocks[0], ContractContext{})
	b.Kind = "dense_grid"
	for i := range metas {
		b.ParameterIndices = append(b.ParameterIndices, i)
	}
	b.Boundaries = []ContractBoundary{{ID: b.OwnerID + "/prediction", OwnerID: b.OwnerID, Stages: []string{"emit"}, ObservationUnit: "independent_grid_record", Commit: "evaluation_only_no_cross_record_state", Description: "Configured feed-forward graph; separate stage weights do not imply iterative refinement"}}
	for _, op := range p.Ops {
		if op.Code == OpSpatialEMA {
			b.Boundaries = append(b.Boundaries, ContractBoundary{
				ID: b.OwnerID + "/statistics/" + op.Inputs[0], OwnerID: b.OwnerID,
				Stages: []string{"observe", "update"}, ObservationUnit: "real_grid_batch_per_branch",
				Commit:      "successful_optimizer_update",
				Description: "One running mean and sigma update from equally weighted branch observations; read-only at evaluation",
			})
		}
	}
	p.BlockContracts = []BlockContract{b}
	pc := programContract(p)
	pc.SelectedOutput = selected
	for j := range pc.Representations {
		r := &pc.Representations[j]
		if len(r.Tensor.Shape) == 4 {
			r.Tensor = contractTensor(r.Tensor.DType, r.Tensor.Shape, "batch", "height", "width", "channel")
		}
		switch r.Binding {
		case "grid_paired":
			r.Meaning = "paired_input_grid_nhwc"
		case "grid_loss_weights":
			r.Meaning = "nonnegative_spatial_weights"
		case "grid_record_count":
			r.Meaning = "real_records_excluding_padding"
		case "grid_loss_mask":
			r.Meaning = "target_loss_selection_not_input_validity_or_adaptation"
		case "grid_targets":
			r.Meaning = "supervised_target"
		case "grid":
			r.Meaning = "input_grid_nhwc"
		case "grid_vectors":
			r.Meaning = "per_record_vector_unnormalized_unaugmented"
			r.Tensor = contractTensor(r.Tensor.DType, r.Tensor.Shape, "batch", "feature")
		case "predictions":
			r.Meaning = "selected_output_grid_nhwc"
			if cfg.DenseRegression.Loss == GridWeightedBCE {
				r.Meaning = "binary_logits_nhwc"
			}
		}
	}
	// Preserve axis provenance through explicit transposes, including detached
	// activations; element-count equality cannot establish layout compatibility.
	axes := map[string][]string{"x": {"batch", "height", "width", "channel"}}
	if cfg.InputAdapter.PairedGrid != nil {
		axes["z"] = axes["x"]
	}
	if cfg.InputAdapter.VectorDim > 0 {
		axes["v"] = []string{"batch", "feature"}
	}
	for _, op := range cfg.Blocks[0].Ops {
		names := append([]string(nil), axes[op.Inputs[0]]...)
		if len(names) == 0 {
			for j := range shapes[op.Output] {
				names = append(names, fmt.Sprintf("axis_%d", j))
			}
		}
		if op.Op == "transpose" {
			original := append([]string(nil), names...)
			for j, v := range op.Params["axes"].([]interface{}) {
				a, _ := gridInteger(v)
				names[j] = original[a]
			}
		}
		polarAxes := len(names) == 4 && names[1] == "angle" && names[2] == "radius"
		switch op.Op {
		case "conv2d", "conv_transpose2d", "max_pool2d", "xcorr2d":
			if !polarAxes {
				names = []string{"batch", "height", "width", "channel"}
			}
		case "cartesian_to_polar":
			names = []string{"batch", "angle", "radius", "channel"}
		case "polar_to_cartesian":
			names = []string{"batch", "height", "width", "channel"}
		}
		if op.Op == "reshape" {
			names = []string{"batch"}
			for j := 1; j < len(shapes[op.Output]); j++ {
				names = append(names, fmt.Sprintf("axis_%d", j))
			}
		}
		axes[op.Output] = names
		out := prefix + op.Output
		if !needed[out] {
			continue
		}
		pc.Representations = append(pc.Representations, ContractRepresentation{ID: "internal:" + out, Binding: out, Direction: "internal", Meaning: "graph_activation", Tensor: contractTensor(TensorFloat32, shapes[op.Output], names...)})
		if isPolarOp(op.Op) {
			pc.DetachedEdges = append(pc.DetachedEdges, ContractEdge{bindings["v"], out})
		}
		if op.Op == "stop_gradient" || op.Op == "cartesian_to_polar" {
			in, bound := bindings[op.Inputs[0]]
			if !bound {
				in = prefix + op.Inputs[0]
			}
			pc.DetachedEdges = append(pc.DetachedEdges, ContractEdge{in, out})
		}
	}
	// Record the exact detached operations and output selection so validation
	// catches changes to gradient boundaries and provenance, not just shapes.
	for _, op := range p.Ops {
		if op.Code == OpXCorr2D || op.Code == OpSpatialBatchNorm || op.Code == OpSpatialEMA || op.Code == OpStopGradient || op.Code == OpCartesianToPolar || op.Code == OpPolarToCartesian || (len(op.Outputs) == 1 && op.Outputs[0] == "predictions") {
			pc.Ops = append(pc.Ops, contractOpBinding(op))
		}
	}
	if err := ValidateProgramContract(p, &pc); err != nil {
		return err
	}
	c := assembleModelContract(cfg, NativeFull, p, metas, pc)
	if err := ValidateModelContract(c); err != nil {
		return err
	}
	p.Contract = &pc
	return nil
}
