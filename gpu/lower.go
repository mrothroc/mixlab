// Package gpu provides the MLX Metal backend for mixlab's IR execution.
// This file lowers an ir.Program (pure Go) to a gpu.Program (C++ handle).
package gpu

import (
	"fmt"

	ir "github.com/mrothroc/mixlab/arch"
)

// irToGPUOp maps ir.Op* codes to gpu.Op* codes.
// They are intentionally aligned, but this mapping makes the contract explicit.
var irToGPUOp = map[int]int{
	ir.OpEmbed:                OpEmbed,
	ir.OpMatMul:               OpMatMul,
	ir.OpAdd:                  OpAdd,
	ir.OpMul:                  OpMul,
	ir.OpScalarMul:            OpScalarMul,
	ir.OpSigmoid:              OpSigmoid,
	ir.OpSiLU:                 OpSiLU,
	ir.OpSoftmax:              OpSoftmax,
	ir.OpReshape:              OpReshape,
	ir.OpTranspose:            OpTranspose,
	ir.OpSlice:                OpSlice,
	ir.OpConcat:               OpConcat,
	ir.OpCausalMask:           OpCausalMask,
	ir.OpCrossEntropy:         OpCrossEntropy,
	ir.OpCrossEntropyPerToken: OpCrossEntropyPerToken,
	ir.OpDropout:              OpDropout,
	ir.OpSquare:               OpSquare,
	ir.OpSub:                  OpSub,
	ir.OpDiv:                  OpDiv,
	ir.OpWhere:                OpWhere,
	ir.OpLessThan:             OpLessThan,
	ir.OpGreaterEq:            OpGreaterEq,
	ir.OpArange:               OpArange,
	ir.OpMeanAxis:             OpMeanAxis,
	ir.OpFull:                 OpFull,
	ir.OpRMSNorm:              OpRMSNorm,
	ir.OpRoPE:                 OpRoPE,
	ir.OpSqrt:                 OpSqrt,
	ir.OpRSqrt:                OpRSqrt,
	ir.OpExp:                  OpExp,
	ir.OpOuter:                OpOuter,
	ir.OpGELU:                 OpGELU,
	ir.OpReLU:                 OpReLU,
	ir.OpTanh:                 OpTanh,
	ir.OpScan:                 OpScan,
	ir.OpGatherPositions:      OpGatherPositions,
	ir.OpScatterPositions:     OpScatterPositions,
	ir.OpRoPEIndexed:          OpRoPEIndexed,
	ir.OpLeakyReLU:            OpLeakyReLU,
	ir.OpXSAProject:           OpXSAProject,
	ir.OpMatrixScan:           OpMatrixScan,
	ir.OpScanTV:               OpScanTV,
	ir.OpSoftplus:             OpSoftplus,
	ir.OpGatedDeltaScan:       OpGatedDeltaScan,
	ir.OpStopGradient:         OpStopGradient,
	ir.OpDepthwiseConv1D:      OpDepthwiseConv1D,
	ir.OpMamba3SelectiveScan:  OpMamba3SelectiveScan,
	ir.OpMamba3CanonicalBlock: OpMamba3CanonicalBlock,
	ir.OpRandomNormal:         OpRandomNormal,
	ir.OpFirstByteMaskedCE:    OpFirstByteMaskedCE,
	ir.OpMaskedCrossEntropy:   OpMaskedCrossEntropy,
	ir.OpMaskedCEPerToken:     OpMaskedCEPerToken,
	ir.OpDistillationKL:       OpDistillationKL,
	ir.OpHGRN2Scan:            OpHGRN2Scan,
	ir.OpMLSTMScan:            OpMLSTMScan,
	ir.OpDebertaRelativeBias:  OpDebertaRelativeBias,
	ir.OpCharFeatureBag:       OpCharFeatureBag,
	ir.OpMoEFeedForward:       OpMoEFeedForward,
	ir.OpMaskedSmoothL1:       OpMaskedSmoothL1,
	ir.OpZLoss:                OpZLoss,
	ir.OpLog:                  OpLog,
	ir.OpReciprocal:           OpReciprocal,
	ir.OpPow:                  OpPow,
	ir.OpAbs:                  OpAbs,
	ir.OpClamp:                OpClamp,
	ir.OpMinimum:              OpMinimum,
	ir.OpMaximum:              OpMaximum,
	ir.OpGreaterThan:          OpGreaterThan,
	ir.OpLessEq:               OpLessEq,
	ir.OpEqual:                OpEqual,
	ir.OpLayerNorm:            OpLayerNorm,
	ir.OpSelectiveCausalMask:  OpSelectiveCausalMask,
	ir.OpSegmentAttentionMask: OpSegmentAttentionMask,
	ir.OpBlockDiffusionMask:   OpBlockDiffusionMask,
	ir.OpGELUExact:            OpGELUExact,
	ir.OpMaskedBCEWithLogits:  OpMaskedBCEWithLogits,
	ir.OpMaskedBinaryAccuracy: OpMaskedBinaryAccuracy,
	ir.OpEnergyPairwiseLoss:   OpEnergyPairwiseLoss,
	ir.OpEnergySpanPool:       OpEnergySpanPool,
	ir.OpEnergySpanPairwise:   OpEnergySpanPairwise,
	ir.OpSpanPLLPool:          OpSpanPLLPool,
	ir.OpSpanPLLPairwise:      OpSpanPLLPairwise,
	ir.OpMaskedDistillationKL: OpMaskedDistillationKL,
	ir.OpCodebookOffset:       OpCodebookOffset,
	ir.OpReverseValidPrefix:   OpReverseValidPrefix,
	ir.OpConv2D:               OpConv2D,
	ir.OpConvTranspose2D:      OpConvTranspose2D,
	ir.OpMaxPool2D:            OpMaxPool2D,
	ir.OpGroupNorm:            OpGroupNorm,
	ir.OpSpatialPad:           OpSpatialPad,
	ir.OpCartesianToPolar:     OpCartesianToPolar,
	ir.OpPolarToCartesian:     OpPolarToCartesian,
	ir.OpSpatialBatchNorm:     OpSpatialBatchNorm,
	ir.OpSpatialEMA:           OpSpatialEMA,
	ir.OpXCorr2D:              OpXCorr2D,
	ir.OpMaskedSymmetricKL:    OpMaskedSymmetricKL,
	ir.OpMaskedMarginPLL:      OpMaskedMarginPLL,
	ir.OpMaskedZLoss:          OpMaskedZLoss,
	ir.OpTTTMLPScan:           OpTTTMLPScan,
	ir.OpTTTMLPStatefulScan:   OpTTTMLPStatefulScan,
	ir.OpS4D:                  OpS4D,
	ir.OpBatchNorm:            OpBatchNorm,
}

// irToGPUDType maps ir tensor dtype codes to gpu dtype codes.
var irToGPUDType = map[int]int{
	ir.TensorInt32:   TensorInt32,
	ir.TensorFloat32: TensorFloat32,
}

// LowerIRProgram takes a pure-Go ir.Program and produces a gpu.Program
// backed by the C++ MLX IR interpreter. This is the bridge between
// the ir package (no CGO) and the gpu package (all CGO).
func LowerIRProgram(irProg *ir.Program) (*Program, error) {
	if irProg == nil {
		return nil, fmt.Errorf("nil IR program")
	}
	if irProg.NumWeights <= 0 {
		return nil, fmt.Errorf("IR program has no weights")
	}

	gpuProg, err := NewProgram(irProg.NumWeights)
	if err != nil {
		return nil, fmt.Errorf("creating GPU program: %w", err)
	}

	// Declare inputs.
	for _, decl := range irProg.Inputs {
		gpuDType, ok := irToGPUDType[decl.DType]
		if !ok {
			gpuProg.Destroy()
			return nil, fmt.Errorf("unsupported input dtype %d for %q", decl.DType, decl.Name)
		}
		if err := gpuProg.DeclareInput(decl.Name, gpuDType, decl.Shape); err != nil {
			gpuProg.Destroy()
			return nil, fmt.Errorf("declaring input %q: %w", decl.Name, err)
		}
	}

	// Declare outputs.
	for _, decl := range irProg.Outputs {
		gpuDType, ok := irToGPUDType[decl.DType]
		if !ok {
			gpuProg.Destroy()
			return nil, fmt.Errorf("unsupported output dtype %d for %q", decl.DType, decl.Name)
		}
		if err := gpuProg.DeclareOutput(decl.Name, gpuDType, decl.Shape); err != nil {
			gpuProg.Destroy()
			return nil, fmt.Errorf("declaring output %q: %w", decl.Name, err)
		}
	}

	// Emit ops.
	for i, op := range irProg.Ops {
		gpuOp, ok := irToGPUOp[op.Code]
		if !ok {
			gpuProg.Destroy()
			return nil, fmt.Errorf("unsupported IR op code %d at index %d", op.Code, i)
		}
		if err := gpuProg.AddOp(gpuOp, op.Inputs, op.Outputs, op.FloatParams, op.IntParams); err != nil {
			gpuProg.Destroy()
			return nil, fmt.Errorf("adding op %d (code=%d): %w", i, op.Code, err)
		}
	}

	return gpuProg, nil
}
