package arch

import (
	"fmt"
	"strings"
)

// BuildGridPredictionProgram exposes reachable NHWC activations alongside the
// usual predictions, in request order. Select after pruning: a readout cannot
// enable an unused stage or satisfy the paired model's two-input requirement.
func BuildGridPredictionProgram(cfg *ArchConfig, features []string) (*Program, error) {
	p, err := BuildGridIRProgram(cfg, false)
	if err != nil || len(features) == 0 {
		return p, err
	}

	block := cfg.Blocks[0].Name
	prefix := customBlockPrefix("grid", block, 0)
	available := make(map[string]*ContractRepresentation)
	for i := range p.Contract.Representations {
		r := &p.Contract.Representations[i]
		if local, ok := strings.CutPrefix(r.Binding, prefix); ok && r.Direction == "internal" && r.Meaning == "graph_activation" {
			available[block+"."+local] = r
		}
	}
	for _, name := range features {
		r := available[name]
		if r == nil || strings.ContainsRune(name, 0) {
			return nil, fmt.Errorf("grid feature %q must name a reachable operation output (%s.<output>)", name, block)
		}
		if r.Direction == "output" {
			return nil, fmt.Errorf("duplicate grid feature %q", name)
		}
		a := r.Tensor.Axes
		if len(a) != 4 || a[0].Name != "batch" || a[1].Name != "height" || a[2].Name != "width" || a[3].Name != "channel" || a[0].Size != cfg.Training.BatchSize {
			return nil, fmt.Errorf("grid feature %q must have batch, height, width, channel axes (got %v)", name, a)
		}
		r.Direction = "output"
		r.ID = "output:" + r.Binding
		p.DeclareOutput(r.Binding, r.Tensor.DType, r.Tensor.Shape)
	}
	if err := ValidateProgramContract(p, p.Contract); err != nil {
		return nil, err
	}
	return p, nil
}
