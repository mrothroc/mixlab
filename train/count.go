// Package train implements the mixlab command-line modes.
package train

import (
	"fmt"

	"github.com/mrothroc/mixlab/arch"
)

const bytesPerMiB = 1024 * 1024

func runCount(configPath string) error {
	if configPath == "" {
		return fmt.Errorf("-config is required for count mode; pass a JSON config file, e.g.: mixlab -mode count -config examples/plain_3L.json")
	}

	cfg, err := LoadArchConfig(configPath)
	if err != nil {
		return err
	}
	prog, err := BuildIRProgramFromConfig(cfg)
	if err != nil {
		return fmt.Errorf("build IR program: %w", err)
	}
	uniqueParams, expandedParams, err := arch.ParameterCountsFromConfig(cfg)
	if err != nil {
		return fmt.Errorf("compute parameter counts: %w", err)
	}

	float32MiB := float64(uniqueParams*4) / bytesPerMiB
	int8MiB := float64(uniqueParams) / bytesPerMiB

	if expandedParams > uniqueParams {
		fmt.Printf("Total parameters: %d (unique) / %d (with sharing expanded)\n", uniqueParams, expandedParams)
	} else {
		fmt.Printf("Total parameters: %d\n", uniqueParams)
	}
	if activeParams, hasMoE, err := arch.ActiveParameterCountFromConfig(cfg); err != nil {
		return fmt.Errorf("compute active parameter count: %w", err)
	} else if hasMoE {
		fmt.Printf("Active parameters per token: %d\n", activeParams)
		fmt.Println("MoE counts and FLOPs reflect logical top-k routing; dense execution computes every expert.")
	}
	if stateScalars, hasTTTMLP, err := arch.TTTMLPRecurrentStateCountFromConfig(cfg); err != nil {
		return fmt.Errorf("compute TTT-MLP recurrent state count: %w", err)
	} else if hasTTTMLP {
		fmt.Printf("TTT-MLP recurrent state per sequence: %d float scalars (%.2f MiB)\n",
			stateScalars, float64(stateScalars*4)/bytesPerMiB)
	}
	fmt.Printf("Total size (float32, in MB): %.2f\n", float32MiB)
	fmt.Printf("Total size (int8 quantized, in MB): %.2f\n", int8MiB)
	fmt.Printf("Number of blocks: %d\n", countConfigBlocks(cfg))
	fmt.Printf("Number of IR ops: %d\n", len(prog.Ops))
	flops := arch.EstimateFLOPs(cfg)
	fmt.Printf("Forward FLOPs: %s\n", formatFLOPs(flops.ForwardFLOPs))
	if cfg.GridEnabled() {
		shapes, err := computeWeightShapes(cfg)
		if err != nil {
			return err
		}
		var active, buffers int64
		for _, s := range shapes {
			if s.IsBuffer {
				buffers += int64(shapeProduct(s.Shape))
			} else if !s.Frozen {
				active += int64(shapeProduct(s.Shape))
			}
		}
		if buffers > 0 {
			fmt.Printf("Running statistic scalars: %d\n", buffers)
		}
		fmt.Printf("Selected-output trainable parameters: %d\nTraining step FLOPs: unavailable (convolution backward is backend-dependent)\n", active)
		return nil
	}
	if flops.TrainingFLOPsReliable {
		fmt.Printf("Training step FLOPs: %s\n", formatFLOPs(flops.TrainingFLOPs))
		fmt.Printf("FLOPs per token: %s\n", formatFLOPs(flops.FLOPsPerToken))
	} else {
		fmt.Println("Training step FLOPs: unavailable (TTT full-meta-gradient backward is not modeled)")
		fmt.Println("FLOPs per token: unavailable (TTT full-meta-gradient backward is not modeled)")
	}
	return nil
}

func formatFLOPs(f int64) string {
	v := float64(f)
	switch {
	case v >= 1e12:
		return fmt.Sprintf("%.2f TFLOP", v/1e12)
	case v >= 1e9:
		return fmt.Sprintf("%.2f GFLOP", v/1e9)
	case v >= 1e6:
		return fmt.Sprintf("%.2f MFLOP", v/1e6)
	default:
		return fmt.Sprintf("%d FLOP", f)
	}
}

func countConfigBlocks(cfg *ArchConfig) int {
	if cfg == nil {
		return 0
	}
	return len(cfg.Blocks)
}
