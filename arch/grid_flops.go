package arch

import "strings"

func estimateGridFLOPs(cfg *ArchConfig) FLOPsEstimate {
	est := FLOPsEstimate{}
	p, metas, err := buildGridGraph(cfg, false)
	if err != nil {
		return est
	}
	est.ParamCount = countWeightMetaElements(metas)
	est.ExpandedParamCount = est.ParamCount
	shapes := gridInputShapes(cfg)
	for _, w := range cfg.Blocks[0].Weights {
		s, e := gridWeightShape(w.Shape, cfg)
		if e != nil {
			return est
		}
		shapes[w.Name] = s
	}
	// Count only reachable operations; a full inventory may include idle stages.
	used := map[string]bool{}
	for _, op := range p.Ops {
		for _, out := range op.Outputs {
			used[out] = true
		}
	}
	prefix := tmpName("grid_custom_"+strings.ToLower(strings.TrimSpace(cfg.Blocks[0].Name)), 0) + "_"
	for _, op := range cfg.Blocks[0].Ops {
		s, e := gridOpShape(op, shapes, map[string]int{})
		if e != nil {
			return FLOPsEstimate{}
		}
		shapes[op.Output] = s
		if !used[prefix+op.Output] {
			continue
		}
		n := int64(1)
		for _, d := range s {
			n *= int64(d)
		}
		switch op.Op {
		case "cartesian_to_polar", "polar_to_cartesian":
			// Four weighted samples and three additions per output value.
			// Coordinate trig/index generation and scatter costs are not modeled.
			est.ForwardFLOPs += 7 * n
		case "spatial_batch_norm":
			est.ForwardFLOPs += 9*n + 2*int64(s[3])
		case "group_norm":
			// Mean, centering, square/variance, normalization and affine;
			// epsilon and reciprocal-square-root once per sample/group.
			groups, _, _ := groupNormParams(op.Params)
			est.ForwardFLOPs += 9*n + 2*int64(s[0])*int64(groups)
		case "conv2d", "xcorr2d":
			kernel := op.Inputs[1]
			if op.Op == "xcorr2d" {
				kernel = op.Inputs[0]
			}
			w := shapes[kernel]
			est.ForwardFLOPs += 2 * n * int64(w[1]) * int64(w[2]) * int64(w[3])
		case "conv_transpose2d":
			in := shapes[op.Inputs[0]]
			w := shapes[op.Inputs[1]]
			est.ForwardFLOPs += 2 * int64(in[0]) * int64(in[1]) * int64(in[2]) * int64(in[3]) * int64(w[1]) * int64(w[2]) * int64(w[3])
		case "relu", "add", "sub", "mul":
			est.ForwardFLOPs += n
		case "max_pool2d":
			k, _, _, _ := spatialParams(op.Params)
			est.ForwardFLOPs += n * int64(k*k-1)
		}
	}
	// Forward is analytical; backend convolution backward costs are not modeled.
	return est
}
