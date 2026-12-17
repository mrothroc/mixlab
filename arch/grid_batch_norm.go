package arch

import "fmt"

func spatialNormShape(op OpSpec, inputs [][]int) ([]int, error) {
	if len(inputs) != 5 || len(inputs[0]) != 4 {
		return nil, fmt.Errorf("spatial_batch_norm requires NHWC input, gamma, beta, running mean and running sigma")
	}
	c := inputs[0][3]
	for _, s := range inputs[1:] {
		if len(s) != 1 || s[0] != c {
			return nil, fmt.Errorf("spatial_batch_norm requires four [%d] vectors", c)
		}
	}
	for k, v := range op.Params {
		rate, err := valueToFloat(v)
		_, str := v.(string)
		if k != "rate" || err != nil || str || !(rate > 0 && rate <= 1) {
			return nil, fmt.Errorf("spatial_batch_norm accepts only a numeric rate in (0,1]")
		}
	}
	return append([]int(nil), inputs[0]...), nil
}

// GridSpatialNorm identifies a tied set of logical checkpoint tensors.
type GridSpatialNorm struct{ Gamma, Beta, Mean, Sigma string }

func (cfg *ArchConfig) GridSpatialNorms() []GridSpatialNorm {
	var out []GridSpatialNorm
	if !cfg.GridEnabled() || cfg.InputAdapter.PairedGrid == nil || len(cfg.Blocks) != 1 {
		return nil
	}
	b := cfg.Blocks[0]
	seen := map[string]bool{}
	for _, op := range b.Ops {
		if op.Op != "spatial_batch_norm" || len(op.Inputs) != 5 || seen[op.Inputs[3]] {
			continue
		}
		seen[op.Inputs[3]] = true
		name := func(i int) string { return b.Name + "." + op.Inputs[i] }
		out = append(out, GridSpatialNorm{name(1), name(2), name(3), name(4)})
	}
	return out
}

// Validate identities after binding to IR weights, before lowering observations.
// A shared norm is one indivisible set, with at most one use per paired branch.
func bindSpatialNorms(cfg *ArchConfig, p *Program, metas []WeightMeta, supervised bool) error {
	declared := 0
	for _, op := range cfg.Blocks[0].Ops {
		if op.Op == "spatial_batch_norm" {
			declared++
		}
	}
	if declared == 0 {
		return nil
	}
	if cfg.InputAdapter.PairedGrid == nil {
		return fmt.Errorf("spatial_batch_norm requires paired_grid")
	}
	weights := map[string]int{}
	for i := range metas {
		weights[weightName(i)] = i
	}
	type reducer struct {
		names  [4]string
		rate   float32
		source int
		inputs []string
	}
	var reducers []*reducer
	owners := map[string]*reducer{}
	// Provenance, not the op name or declaration order, distinguishes the
	// two branches from a post-join activation.
	const x, z = 1, 2
	sources := map[string]int{"grid": x, "grid_paired": z}
	for i := range p.Ops {
		op := &p.Ops[i]
		source := 0
		for _, in := range op.Inputs {
			source |= sources[in]
		}
		for _, out := range op.Outputs {
			sources[out] = source
		}
		if op.Code != OpSpatialBatchNorm {
			continue
		}
		if source == 0 {
			return fmt.Errorf("spatial_batch_norm input must depend on a grid")
		}
		declared--
		names := [4]string(op.Inputs[1:5])
		rate := float32(.05)
		if len(op.FloatParams) > 0 {
			rate = op.FloatParams[0]
		}
		op.FloatParams = nil
		r := owners[names[2]]
		if r == nil {
			r = &reducer{names: names, rate: rate, source: source, inputs: []string{names[2], names[3]}}
			reducers = append(reducers, r)
			for slot, name := range names {
				idx, ok := weights[name]
				if !ok || owners[name] != nil {
					return fmt.Errorf("spatial_batch_norm requires four distinct, consistently shared declared weights")
				}
				owners[name] = r
				if err := initSpatialNormWeight(cfg.Blocks[0].Weights[idx], &metas[idx], slot); err != nil {
					return err
				}
			}
		} else if names != r.names || rate != r.rate || r.source&source != 0 || len(r.inputs) != 4 {
			return fmt.Errorf("shared spatial_batch_norm requires consistent weights and rate, and one observation per input branch")
		}
		prefix := fmt.Sprintf("grid_obs_%d", i)
		obs := []string{prefix + "_mean", prefix + "_sigma"}
		r.inputs = append(r.inputs, obs...)
		if supervised {
			op.Inputs = append(op.Inputs, "grid_record_count")
			op.Outputs = append(op.Outputs, obs...)
		}
	}
	if declared != 0 {
		return fmt.Errorf("spatial_batch_norm must contribute to the selected output")
	}
	for _, op := range p.Ops {
		for i, name := range op.Inputs {
			if owners[name] != nil && (op.Code != OpSpatialBatchNorm || i == 0) {
				return fmt.Errorf("spatial_batch_norm weight %s has another consumer", metas[weights[name]].Name)
			}
		}
	}
	if supervised {
		for _, r := range reducers {
			p.AddOp(OpSpatialEMA, r.inputs, []string{"grid_next_" + r.names[2], "grid_next_" + r.names[3]}, []float32{r.rate}, nil)
		}
	}
	return nil
}

func initSpatialNormWeight(w WeightSpec, m *WeightMeta, slot int) error {
	kind := "zero"
	if slot == 0 {
		kind = "one"
	}
	if w.Init != nil && w.Init.Kind != kind {
		return fmt.Errorf("spatial_batch_norm weight %s requires %s initialization", m.Name, kind)
	}
	if slot >= 2 {
		m.IsBuffer, m.Frozen = true, true
	}
	if w.Init != nil {
		return nil
	}
	w.Init = &CustomWeightInit{Kind: kind}
	return gridWeightInit(w, m, nil)
}
