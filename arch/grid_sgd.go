package arch

import (
	"fmt"
	"math"
)

const OptimizerSGDCoupled = "sgd_coupled"

// GridSGDSpec applies to the consumer slot, not the tensor's name or rank.
type GridSGDSpec struct {
	Momentum              float32 `json:"momentum"`
	ConvBiasLRMultiplier  float32 `json:"conv_bias_lr_multiplier"`
	NormScaleLRMultiplier float32 `json:"norm_scale_lr_multiplier"`
}

type GridEpochDecaySpec struct {
	Epochs  int     `json:"epochs"`
	FinalLR float32 `json:"final_lr"`
}

func validateGridTrainingPolicy(cfg *ArchConfig) error {
	t := cfg.Training
	sgd := t.Optimizer == OptimizerSGDCoupled
	if !sgd && t.GridSGD == nil && t.GridEpochDecay == nil {
		return nil
	}
	if !cfg.GridEnabled() || cfg.InputAdapter.PairedGrid == nil {
		return fmt.Errorf("sgd_coupled, grid_sgd and grid_epoch_decay require paired_grid")
	}
	if sgd != (t.GridSGD != nil) {
		return fmt.Errorf("training.grid_sgd and optimizer sgd_coupled must be supplied together")
	}
	base := float32(t.LR)
	if !(base > 0 && base <= math.MaxFloat32) {
		return fmt.Errorf("grid SGD and epoch schedules require positive finite training.lr")
	}
	if d := t.GridEpochDecay; d != nil {
		if d.Epochs < 2 || !(d.FinalLR > 0 && d.FinalLR <= base) {
			return fmt.Errorf("training.grid_epoch_decay requires epochs >= 2 and 0 < final_lr <= lr")
		}
		if len(t.Phases) != 0 || t.LRScheduleSteps != 0 || t.WarmupSteps != 0 || t.WarmupRatio != 0 ||
			t.HoldSteps != 0 || t.WarmdownSteps != 0 || t.MinLRFractionConfigured() {
			return fmt.Errorf("training.grid_epoch_decay cannot be mixed with phases or step schedule controls")
		}
	}
	if p := t.GridSGD; p != nil {
		if !(p.Momentum >= 0 && p.Momentum < 1) {
			return fmt.Errorf("training.grid_sgd.momentum must be in [0,1)")
		}
		for _, mult := range []float32{p.ConvBiasLRMultiplier, p.NormScaleLRMultiplier} {
			if rate := base * mult; !(rate > 0 && rate <= math.MaxFloat32) {
				return fmt.Errorf("training.grid_sgd requires positive finite conv_bias_lr_multiplier and norm_scale_lr_multiplier rates")
			}
		}
		if t.EffectiveWeightDecayPolicy() != WeightDecayPolicyMatrixOnly || t.GradClip != 0 ||
			t.MatrixLR != base || t.ScalarLR != base || t.EmbedLR != base || t.HeadLR != base ||
			t.MatrixWeightDecay != t.WeightDecay || t.ScalarWeightDecay != t.WeightDecay ||
			t.EmbedWeightDecay != t.WeightDecay || t.HeadWeightDecay != t.WeightDecay {
			return fmt.Errorf("sgd_coupled uses global lr, kernel-only weight_decay and grid_sgd multipliers; no clipping or per-group overrides")
		}
	}
	return nil
}

const (
	GridKernelRole     = "grid_kernel"
	GridConvBiasRole   = "grid_conv_bias"
	GridNormScaleRole  = "grid_norm_scale"
	GridNormOffsetRole = "grid_norm_offset"
)

// A declaration shared between branches owns exactly one momentum state.
func bindGridSGDRoles(cfg *ArchConfig, metas []WeightMeta) error {
	t, block := cfg.Training, cfg.Blocks[0]
	if t.GridSGD == nil {
		return fmt.Errorf("sgd_coupled requires training.grid_sgd")
	}
	weights := make(map[string]*WeightMeta, len(metas))
	for i, w := range block.Weights {
		weights[w.Name] = &metas[i]
	}
	for _, op := range block.Ops {
		for slot, input := range op.Inputs {
			m := weights[input]
			if m == nil || m.IsBuffer || m.Frozen {
				continue
			}
			var role string
			switch op.Op {
			case "conv2d", "conv_transpose2d":
				if slot == 1 {
					role = GridKernelRole
				}
				if slot == 2 {
					role = GridConvBiasRole
				}
			case "spatial_batch_norm":
				if slot == 1 {
					role = GridNormScaleRole
				}
				if slot == 2 {
					role = GridNormOffsetRole
				}
			}
			if role == "" || m.OptimizerRole != "" && m.OptimizerRole != role {
				return fmt.Errorf("sgd_coupled: unsupported or conflicting role for %q at %s input %d", m.Name, op.Output, slot)
			}
			m.OptimizerRole = role
		}
	}
	for i := range metas {
		m := &metas[i]
		if m.IsBuffer || m.Frozen {
			continue
		}
		m.OptimizerLR = float32(t.LR)
		m.ForceNoDecay = m.OptimizerRole != GridKernelRole
		switch m.OptimizerRole {
		case GridKernelRole:
			m.OptimizerWeightDecay = t.WeightDecay
		case GridConvBiasRole:
			m.OptimizerLR *= t.GridSGD.ConvBiasLRMultiplier
		case GridNormScaleRole:
			m.OptimizerLR *= t.GridSGD.NormScaleLRMultiplier
		case GridNormOffsetRole:
		default:
			return fmt.Errorf("sgd_coupled: unresolved optimizer role for %q", m.Name)
		}
	}
	return nil
}
