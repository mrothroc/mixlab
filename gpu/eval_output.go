//go:build mlx && cgo && (darwin || linux)

package gpu

/*
#include <stdlib.h>
#include "mlx_bridge.h"
*/
import "C"

import (
	"fmt"
	"unsafe"
)

func evalProgramOutput(program *Program, weightHandles []int64, inputs []TensorInput, outputName string) ([]float32, error) {
	cInputs, cleanup, err := marshalTensorInputs(inputs)
	if err != nil {
		return nil, err
	}
	defer cleanup()

	cWeights := make([]C.int64_t, len(weightHandles))
	for i, handle := range weightHandles {
		cWeights[i] = C.int64_t(handle)
	}
	cName := C.CString(outputName)
	defer C.free(unsafe.Pointer(cName))

	size := int(C.mlx_ir_eval_program_output_size_named_for_output(
		C.int64_t(program.handle),
		(*C.int64_t)(unsafe.Pointer(&cWeights[0])),
		C.int(len(cWeights)),
		(*C.mlx_tensor_input)(unsafe.Pointer(&cInputs[0])),
		C.int(len(cInputs)),
		cName,
	))
	if size <= 0 {
		return nil, fmt.Errorf("mlx_ir_eval_program_output_size_named_for_output failed for %q", outputName)
	}

	out := make([]float32, size)
	rc := int(C.mlx_ir_eval_program_named_for_output(
		C.int64_t(program.handle),
		(*C.int64_t)(unsafe.Pointer(&cWeights[0])),
		C.int(len(cWeights)),
		(*C.mlx_tensor_input)(unsafe.Pointer(&cInputs[0])),
		C.int(len(cInputs)),
		cName,
		(*C.float)(unsafe.Pointer(&out[0])),
		C.int(len(out)),
	))
	if rc != 0 {
		return nil, fmt.Errorf("mlx_ir_eval_program_named_for_output failed for %q", outputName)
	}
	return out, nil
}

func evalProgramOutputs(program *Program, weightHandles []int64, inputs []TensorInput, outputNames []string, outputSizes []int) (map[string][]float32, error) {
	cInputs, cleanup, err := marshalTensorInputs(inputs)
	if err != nil {
		return nil, err
	}
	defer cleanup()

	cWeights := make([]C.int64_t, len(weightHandles))
	for i, handle := range weightHandles {
		cWeights[i] = C.int64_t(handle)
	}
	// Cleanup visits every slot even if an intermediate buffer allocation fails.
	nameArray := C.calloc(C.size_t(len(outputNames)), C.size_t(unsafe.Sizeof(uintptr(0))))
	outArray := C.calloc(C.size_t(len(outputNames)), C.size_t(unsafe.Sizeof(uintptr(0))))
	sizeArray := C.malloc(C.size_t(len(outputNames)) * C.size_t(unsafe.Sizeof(C.int(0))))
	if nameArray == nil || outArray == nil || sizeArray == nil {
		if nameArray != nil {
			C.free(nameArray)
		}
		if outArray != nil {
			C.free(outArray)
		}
		if sizeArray != nil {
			C.free(sizeArray)
		}
		return nil, fmt.Errorf("allocating output arrays for mlx_ir_eval_program_named_outputs failed")
	}
	defer C.free(nameArray)
	defer C.free(outArray)
	defer C.free(sizeArray)

	cNames := unsafe.Slice((**C.char)(nameArray), len(outputNames))
	cOuts := unsafe.Slice((**C.float)(outArray), len(outputNames))
	cSizes := unsafe.Slice((*C.int)(sizeArray), len(outputNames))
	defer func() {
		for _, name := range cNames {
			if name != nil {
				C.free(unsafe.Pointer(name))
			}
		}
		for _, out := range cOuts {
			if out != nil {
				C.free(unsafe.Pointer(out))
			}
		}
	}()
	for i, name := range outputNames {
		cNames[i] = C.CString(name)
		cOuts[i] = (*C.float)(C.malloc(C.size_t(outputSizes[i]) * C.size_t(unsafe.Sizeof(C.float(0)))))
		if cOuts[i] == nil {
			return nil, fmt.Errorf("allocating output buffer for %q failed", name)
		}
		cSizes[i] = C.int(outputSizes[i])
	}
	rc := int(C.mlx_ir_eval_program_named_outputs(
		C.int64_t(program.handle),
		(*C.int64_t)(unsafe.Pointer(&cWeights[0])),
		C.int(len(cWeights)),
		(*C.mlx_tensor_input)(unsafe.Pointer(&cInputs[0])),
		C.int(len(cInputs)),
		(**C.char)(nameArray),
		C.int(len(cNames)),
		(**C.float)(outArray),
		(*C.int)(sizeArray),
	))
	if rc != 0 {
		return nil, fmt.Errorf("mlx_ir_eval_program_named_outputs failed for %v", outputNames)
	}
	out := make(map[string][]float32, len(outputNames))
	for i, name := range outputNames {
		values := make([]float32, outputSizes[i])
		cValues := unsafe.Slice(cOuts[i], outputSizes[i])
		for j, v := range cValues {
			values[j] = float32(v)
		}
		out[name] = values
	}
	return out, nil
}

func evalProgramHandleOutputs(program *Program, weightHandles []int64, inputs []TensorInput, handleInputs []HandleInput, outputNames []string) ([]int64, error) {
	cInputs, cleanup, err := marshalTensorInputs(inputs)
	if err != nil {
		return nil, err
	}
	defer cleanup()

	cWeights := make([]C.int64_t, len(weightHandles))
	for i, handle := range weightHandles {
		cWeights[i] = C.int64_t(handle)
	}
	inputNameArray := C.malloc(C.size_t(len(handleInputs)) * C.size_t(unsafe.Sizeof(uintptr(0))))
	inputHandleArray := C.malloc(C.size_t(len(handleInputs)) * C.size_t(unsafe.Sizeof(C.int64_t(0))))
	outputNameArray := C.malloc(C.size_t(len(outputNames)) * C.size_t(unsafe.Sizeof(uintptr(0))))
	outputHandleArray := C.malloc(C.size_t(len(outputNames)) * C.size_t(unsafe.Sizeof(C.int64_t(0))))
	if inputNameArray == nil || inputHandleArray == nil || outputNameArray == nil || outputHandleArray == nil {
		for _, ptr := range []unsafe.Pointer{inputNameArray, inputHandleArray, outputNameArray, outputHandleArray} {
			if ptr != nil {
				C.free(ptr)
			}
		}
		return nil, fmt.Errorf("allocating handle I/O arrays failed")
	}
	defer C.free(inputNameArray)
	defer C.free(inputHandleArray)
	defer C.free(outputNameArray)
	defer C.free(outputHandleArray)

	cInputNames := unsafe.Slice((**C.char)(inputNameArray), len(handleInputs))
	cInputHandles := unsafe.Slice((*C.int64_t)(inputHandleArray), len(handleInputs))
	cOutputNames := unsafe.Slice((**C.char)(outputNameArray), len(outputNames))
	cOutputHandles := unsafe.Slice((*C.int64_t)(outputHandleArray), len(outputNames))
	defer func() {
		for _, name := range cInputNames {
			if name != nil {
				C.free(unsafe.Pointer(name))
			}
		}
		for _, name := range cOutputNames {
			if name != nil {
				C.free(unsafe.Pointer(name))
			}
		}
	}()
	for i, input := range handleInputs {
		cInputNames[i] = C.CString(input.Name)
		cInputHandles[i] = C.int64_t(input.Handle)
	}
	for i, name := range outputNames {
		cOutputNames[i] = C.CString(name)
	}

	rc := int(C.mlx_ir_eval_program_handle_outputs(
		C.int64_t(program.handle),
		(*C.int64_t)(unsafe.Pointer(&cWeights[0])),
		C.int(len(cWeights)),
		(*C.mlx_tensor_input)(unsafe.Pointer(&cInputs[0])),
		C.int(len(cInputs)),
		(**C.char)(inputNameArray),
		(*C.int64_t)(inputHandleArray),
		C.int(len(handleInputs)),
		(**C.char)(outputNameArray),
		C.int(len(outputNames)),
		(*C.int64_t)(outputHandleArray),
	))
	if rc != 0 {
		return nil, fmt.Errorf("mlx_ir_eval_program_handle_outputs failed for %v", outputNames)
	}
	out := make([]int64, len(outputNames))
	for i, handle := range cOutputHandles {
		out[i] = int64(handle)
	}
	return out, nil
}

func mlxTrainerSampleCategoricalOutput(t TrainerHandle, inputs []TensorInput, outputName string, rows, vocab int, temperature float32, seed uint64, allowCompile bool, out []int32) error {
	if len(out) != rows {
		return fmt.Errorf("categorical output buffer length=%d, want rows=%d", len(out), rows)
	}
	cInputs, cleanup, err := marshalTensorInputs(inputs)
	if err != nil {
		return err
	}
	defer cleanup()

	cName := C.CString(outputName)
	defer C.free(unsafe.Pointer(cName))

	allow := C.int(0)
	if allowCompile {
		allow = C.int(1)
	}
	rc := int(C.mlx_ir_trainer_sample_categorical_output_with_options(
		C.int64_t(t),
		(*C.mlx_tensor_input)(unsafe.Pointer(&cInputs[0])),
		C.int(len(cInputs)),
		cName,
		C.int(rows),
		C.int(vocab),
		C.float(temperature),
		C.uint64_t(seed),
		allow,
		(*C.int)(unsafe.Pointer(&out[0])),
		C.int(len(out)),
	))
	if rc != 0 {
		return fmt.Errorf("mlx_ir_trainer_sample_categorical_output failed for %q", outputName)
	}
	return nil
}

func mlxTrainerCompileStats(t TrainerHandle) (TrainerCompileStats, error) {
	var trainHits, trainMisses, evalHits, evalMisses, samplerHits, samplerMisses C.uint64_t
	rc := int(C.mlx_ir_trainer_compile_stats(
		C.int64_t(t),
		&trainHits,
		&trainMisses,
		&evalHits,
		&evalMisses,
		&samplerHits,
		&samplerMisses,
	))
	if rc != 0 {
		return TrainerCompileStats{}, fmt.Errorf("mlx_ir_trainer_compile_stats failed")
	}
	return TrainerCompileStats{
		TrainingStepCacheHits:         uint64(trainHits),
		TrainingStepCacheMisses:       uint64(trainMisses),
		NamedEvalCacheHits:            uint64(evalHits),
		NamedEvalCacheMisses:          uint64(evalMisses),
		CategoricalSamplerCacheHits:   uint64(samplerHits),
		CategoricalSamplerCacheMisses: uint64(samplerMisses),
	}, nil
}

func mlxTrainerOptimizerStats(t TrainerHandle) (TrainerOptimizerStats, error) {
	var attempted, committed, skipped, consecutiveSkipped C.uint64_t
	var lastSkipped C.int
	var lossBad, gradientBad, stateBad C.uint64_t
	rc := int(C.mlx_ir_trainer_optimizer_stats(
		C.int64_t(t),
		&attempted,
		&committed,
		&skipped,
		&consecutiveSkipped,
		&lastSkipped,
		&lossBad,
		&gradientBad,
		&stateBad,
	))
	if rc != 0 {
		return TrainerOptimizerStats{}, fmt.Errorf("mlx_ir_trainer_optimizer_stats failed")
	}
	return TrainerOptimizerStats{
		AttemptedSteps:        uint64(attempted),
		CommittedSteps:        uint64(committed),
		SkippedSteps:          uint64(skipped),
		ConsecutiveSkipped:    uint64(consecutiveSkipped),
		LastStepSkipped:       lastSkipped != 0,
		LastLossNonfinite:     uint64(lossBad),
		LastGradientNonfinite: uint64(gradientBad),
		LastStateNonfinite:    uint64(stateBad),
	}, nil
}

func mlxTrainerBackwardTraceStats(t TrainerHandle) (TrainerBackwardTraceStats, error) {
	var badEdges C.uint64_t
	var firstForwardBadOp, firstForwardBadOpType, firstForwardBadOutput C.int
	var firstBadOp, firstBadOpType, firstBadInput C.int
	rc := int(C.mlx_ir_trainer_backward_trace_stats(
		C.int64_t(t),
		&badEdges,
		&firstForwardBadOp,
		&firstForwardBadOpType,
		&firstForwardBadOutput,
		&firstBadOp,
		&firstBadOpType,
		&firstBadInput,
	))
	if rc != 0 {
		return TrainerBackwardTraceStats{}, fmt.Errorf("mlx_ir_trainer_backward_trace_stats failed")
	}
	return TrainerBackwardTraceStats{
		BadEdges:              uint64(badEdges),
		FirstForwardBadOp:     int(firstForwardBadOp),
		FirstForwardBadOpType: int(firstForwardBadOpType),
		FirstForwardBadOutput: int(firstForwardBadOutput),
		FirstBadOp:            int(firstBadOp),
		FirstBadOpType:        int(firstBadOpType),
		FirstBadInput:         int(firstBadInput),
	}, nil
}
