//go:build mlx && cgo && (darwin || linux)

package gpu

import (
	"fmt"
	"math"
	"strings"

	"github.com/mrothroc/mixlab/arch"
)

// SetCUDAGraphLimits configures MLX's CUDA graph batch size.
// Must be called before Available() or any other GPU function.
// Values <= 0 are ignored.
func SetCUDAGraphLimits(maxOps, maxMB int) {
	setCUDAGraphLimitEnv(maxOps, maxMB)
}

func Available() bool {
	return mlxInit() == 0
}

func DeviceName() string {
	return mlxDeviceName()
}

// StartMamba3MetalPrewarm begins best-effort asynchronous Metal pipeline
// compilation. Call WaitMamba3MetalPrewarm before the first Mamba3 evaluation.
func StartMamba3MetalPrewarm() error {
	return mlxStartMamba3MetalPrewarm()
}

func WaitMamba3MetalPrewarm() error {
	return mlxWaitMamba3MetalPrewarm()
}

func FromData(data []float32, rows, cols int) (int64, error) {
	if rows <= 0 || cols <= 0 {
		return 0, fmt.Errorf("invalid tensor shape rows=%d cols=%d; pass positive dimensions to gpu.FromData", rows, cols)
	}
	return FromDataShape(data, []int{rows, cols})
}

func FromDataShape(data []float32, shape []int) (int64, error) {
	total, err := shapeElemCount(shape)
	if err != nil {
		return 0, fmt.Errorf("invalid tensor shape %v: %w", shape, err)
	}
	if len(data) < total {
		return 0, fmt.Errorf("tensor data too small: have=%d need=%d float32 values; provide one element per tensor entry", len(data), total)
	}
	h := mlxFromDataShape(data, shape)
	if h == 0 {
		return 0, fmt.Errorf("mlx tensor upload failed; verify the MLX runtime is installed and the process can access the selected device")
	}
	setHandleSize(h, total)
	return h, nil
}

func FreeHandle(handle int64) {
	if handle == 0 {
		return
	}
	clearHandleSize(handle)
	mlxFreeHandle(handle)
}

func FreeHandles(handles []int64) {
	if len(handles) == 0 {
		return
	}
	for _, handle := range handles {
		clearHandleSize(handle)
	}
	mlxFreeHandles(handles)
}

// ReadHandle evaluates and copies a GPU array handle to host float32 memory.
func ReadHandle(handle int64) ([]float32, error) {
	if handle <= 0 {
		return nil, fmt.Errorf("invalid GPU array handle %d", handle)
	}
	size, ok := getHandleSize(handle)
	if !ok || size <= 0 {
		return nil, fmt.Errorf("unknown GPU array handle %d", handle)
	}
	out := make([]float32, size)
	mlxReadHandle(handle, out)
	return out, nil
}

func NewProgram(nWeights int) (*Program, error) {
	if nWeights <= 0 {
		return nil, fmt.Errorf("invalid nWeights=%d; create GPU programs with at least one trainable weight", nWeights)
	}
	h := mlxCreateProgram(nWeights)
	if h == 0 {
		return nil, fmt.Errorf("mlx_ir_program_create failed; rebuild with `-tags mlx` and verify the MLX native libraries are available")
	}
	return &Program{
		handle:      h,
		nWeights:    nWeights,
		inputDecls:  make(map[string]TensorInput),
		outputDecls: make(map[string]TensorInput),
	}, nil
}

func (p *Program) Destroy() {
	if p == nil || p.handle == 0 {
		return
	}
	mlxDestroyProgram(p.handle)
	p.handle = 0
}

func (p *Program) AddOp(opType int, inputs, outputs []string, floatParams []float32, intParams []int) error {
	if p == nil || p.handle == 0 {
		return fmt.Errorf("invalid GPU program handle; create the program with gpu.NewProgram before declaring ops")
	}
	if len(inputs) > arch.MaxIRInputs || len(outputs) > 8 || len(floatParams) > 4 || len(intParams) > 8 {
		return fmt.Errorf("IR op params exceed bridge limits; keep inputs<=%d outputs<=8 float_params<=4 int_params<=8", arch.MaxIRInputs)
	}
	if err := mlxAddOp(p.handle, opType, inputs, outputs, floatParams, intParams); err != nil {
		return err
	}
	p.opCount++
	p.opTypes = append(p.opTypes, opType)
	return nil
}

func CreateTrainer(program *Program, weightHandles []int64, spec TrainerOptimizerSpec) (TrainerHandle, error) {
	if program == nil || program.handle == 0 {
		return 0, fmt.Errorf("invalid GPU program; create and populate a gpu.Program before creating a trainer")
	}
	if len(weightHandles) == 0 {
		return 0, fmt.Errorf("no weight handles; upload weights with gpu.FromData before creating a trainer")
	}
	if len(weightHandles) != len(spec.Weights) {
		return 0, fmt.Errorf("weight optimizer mismatch: weights=%d specs=%d", len(weightHandles), len(spec.Weights))
	}
	if program.nWeights != len(weightHandles) {
		return 0, fmt.Errorf("program weight mismatch: program=%d weights=%d", program.nWeights, len(weightHandles))
	}
	if len(spec.Groups) == 0 {
		return 0, fmt.Errorf("no optimizer groups; define at least one optimizer group in TrainerOptimizerSpec")
	}
	if spec.ComputeDType != ComputeDTypeFloat32 && spec.ComputeDType != ComputeDTypeBF16 {
		return 0, fmt.Errorf("unsupported trainer compute dtype %d", spec.ComputeDType)
	}
	return mlxCreateTrainer(program.handle, weightHandles, spec)
}

// CreateTrainerWithGroup creates a trainer and attaches an already-validated
// immutable group runtime before the first step.
func CreateTrainerWithGroup(
	program *Program,
	weightHandles []int64,
	spec TrainerOptimizerSpec,
	group *GroupRuntime,
) (TrainerHandle, error) {
	return CreateTrainerWithGroupOptions(
		program,
		weightHandles,
		spec,
		group,
		DistributedTrainerOptions{},
	)
}

const DefaultGradientBucketBytes uint64 = 32 * 1024 * 1024

type DistributedTrainerOptions struct {
	GradientBucketBytes uint64
	AccumulationSteps   int
}

func (o DistributedTrainerOptions) withDefaults() DistributedTrainerOptions {
	if o.GradientBucketBytes == 0 {
		o.GradientBucketBytes = DefaultGradientBucketBytes
	}
	if o.AccumulationSteps == 0 {
		o.AccumulationSteps = 1
	}
	return o
}

func CreateTrainerWithGroupOptions(
	program *Program,
	weightHandles []int64,
	spec TrainerOptimizerSpec,
	group *GroupRuntime,
	options DistributedTrainerOptions,
) (TrainerHandle, error) {
	if group == nil {
		return CreateTrainer(program, weightHandles, spec)
	}
	options = options.withDefaults()
	trainer, err := CreateTrainer(program, weightHandles, spec)
	if err != nil {
		return 0, err
	}
	if err := TrainerSetDistributedOptions(
		trainer,
		options.GradientBucketBytes,
		options.AccumulationSteps,
	); err != nil {
		TrainerDestroy(trainer)
		return 0, err
	}
	if err := group.attachTrainer(trainer); err != nil {
		TrainerDestroy(trainer)
		return 0, err
	}
	return trainer, nil
}

func TrainerSetDistributedOptions(
	trainer TrainerHandle,
	gradientBucketBytes uint64,
	accumulationSteps int,
) error {
	if trainer == 0 {
		return fmt.Errorf("invalid trainer handle")
	}
	if gradientBucketBytes == 0 {
		return fmt.Errorf("gradient bucket bytes must be positive")
	}
	if accumulationSteps <= 0 {
		return fmt.Errorf("gradient accumulation steps must be positive")
	}
	return mlxTrainerSetDistributedOptions(trainer, gradientBucketBytes, accumulationSteps)
}

func TrainerDistributedBucketMetadata(
	trainer TrainerHandle,
) (DistributedBucketMetadata, error) {
	if trainer == 0 {
		return DistributedBucketMetadata{}, fmt.Errorf("invalid trainer handle")
	}
	return mlxTrainerDistributedBucketMetadata(trainer)
}

func TrainerDistributedStepMetrics(
	trainer TrainerHandle,
) (DistributedStepMetrics, error) {
	if trainer == 0 {
		return DistributedStepMetrics{}, fmt.Errorf("invalid trainer handle")
	}
	return mlxTrainerDistributedStepMetrics(trainer)
}

func TrainerArgumentLayoutRebuilds(trainer TrainerHandle) (uint64, error) {
	if trainer == 0 {
		return 0, fmt.Errorf("invalid trainer handle")
	}
	return mlxTrainerArgumentLayoutRebuilds(trainer)
}

func TrainerSetDistributedTestPreUpdateBad(
	trainer TrainerHandle,
	enabled bool,
) error {
	if trainer == 0 {
		return fmt.Errorf("invalid trainer handle")
	}
	return mlxTrainerSetTestPreUpdateBad(trainer, enabled)
}

func TrainerSetProgram(t TrainerHandle, program *Program) error {
	if t == 0 {
		return fmt.Errorf("invalid trainer handle; create the trainer successfully before switching programs")
	}
	if program == nil || program.handle == 0 {
		return fmt.Errorf("invalid GPU program; create and populate a gpu.Program before switching programs")
	}
	if mlxTrainerSetProgram(t, program.handle) != 0 {
		return fmt.Errorf("mlx_ir_trainer_set_program failed")
	}
	return nil
}

// TrainerSetStepOutputNames retains the requested scalar outputs with each
// completed training step. Callers can then read them without a second forward
// pass or flushing a lookahead step.
func TrainerSetStepOutputNames(t TrainerHandle, outputNames []string) error {
	if t == 0 {
		return fmt.Errorf("invalid trainer handle; create the trainer before configuring step outputs")
	}
	for i, name := range outputNames {
		if name == "" {
			return fmt.Errorf("outputNames[%d] is empty", i)
		}
	}
	return mlxTrainerSetStepOutputNames(t, outputNames)
}

func createLegacyAdamTrainer(
	program *Program,
	weightHandles []int64,
	decayFlags []bool,
	lr, beta1, beta2, eps, wd, maxGradNorm float32,
) (TrainerHandle, error) {
	if program == nil || program.handle == 0 {
		return 0, fmt.Errorf("invalid program")
	}
	if len(weightHandles) == 0 {
		return 0, fmt.Errorf("no weight handles")
	}
	if len(weightHandles) != len(decayFlags) {
		return 0, fmt.Errorf("decay flag mismatch: weights=%d flags=%d", len(weightHandles), len(decayFlags))
	}
	if program.nWeights != len(weightHandles) {
		return 0, fmt.Errorf("program weight mismatch: program=%d weights=%d", program.nWeights, len(weightHandles))
	}
	return mlxCreateLegacyAdamTrainer(program.handle, weightHandles, decayFlags, lr, beta1, beta2, eps, wd, maxGradNorm)
}

func TrainerStep(t TrainerHandle, inputs []TensorInput) (float32, error) {
	if t == 0 {
		return 0, fmt.Errorf("invalid trainer handle; create the trainer successfully before running a step")
	}
	return mlxTrainerStep(t, inputs)
}

func TrainerStepWithNormalizer(
	t TrainerHandle,
	inputs []TensorInput,
	lossNormalizer float32,
) (float32, error) {
	if !isFiniteNonNegative(lossNormalizer) {
		return 0, fmt.Errorf("loss_normalizer must be finite and non-negative, got %g", lossNormalizer)
	}
	if err := mlxTrainerSetNextLossNormalizer(t, lossNormalizer); err != nil {
		return 0, err
	}
	return TrainerStep(t, inputs)
}

func TrainerSubmitStep(t TrainerHandle, inputs []TensorInput) error {
	if t == 0 {
		return fmt.Errorf("invalid trainer handle; create the trainer successfully before submitting a step")
	}
	return mlxTrainerSubmitStep(t, inputs)
}

// TrainerSubmitStepWithNormalizer attaches optimizer-step metadata without
// exposing gradients or adding a model-graph input.
func TrainerSubmitStepWithNormalizer(
	t TrainerHandle,
	inputs []TensorInput,
	lossNormalizer float32,
) error {
	if !isFiniteNonNegative(lossNormalizer) {
		return fmt.Errorf("loss_normalizer must be finite and non-negative, got %g", lossNormalizer)
	}
	if err := mlxTrainerSetNextLossNormalizer(t, lossNormalizer); err != nil {
		return err
	}
	return TrainerSubmitStep(t, inputs)
}

func TrainerLastStageTrace(t TrainerHandle) ([]string, error) {
	if t == 0 {
		return nil, fmt.Errorf("invalid trainer handle")
	}
	return mlxTrainerLastStageTrace(t)
}

func isFiniteNonNegative(value float32) bool {
	return !float32IsNaNOrInf(value) && value >= 0
}

func float32IsNaNOrInf(value float32) bool {
	return math.IsNaN(float64(value)) || math.IsInf(float64(value), 0)
}

func splitStageTrace(trace string) []string {
	if trace == "" {
		return nil
	}
	return strings.Split(trace, ",")
}

func TrainerCollectLoss(t TrainerHandle) (float32, error) {
	if t == 0 {
		return 0, fmt.Errorf("invalid trainer handle; create the trainer successfully before collecting a loss")
	}
	return mlxTrainerCollectLoss(t)
}

func TrainerFlush(t TrainerHandle) error {
	if t == 0 {
		return fmt.Errorf("invalid trainer handle; create the trainer successfully before flushing pending work")
	}
	return mlxTrainerFlush(t)
}

func TrainerEvaluate(t TrainerHandle, inputs []TensorInput) (float32, error) {
	if t == 0 {
		return 0, fmt.Errorf("invalid trainer handle; create the trainer successfully before running evaluation")
	}
	return mlxTrainerEvaluate(t, inputs)
}

func TrainerEvaluateWithOutputs(t TrainerHandle, inputs []TensorInput, outputNames []string) (float32, error) {
	if t == 0 {
		return 0, fmt.Errorf("invalid trainer handle; create the trainer successfully before running evaluation")
	}
	if len(outputNames) == 0 {
		return TrainerEvaluate(t, inputs)
	}
	for i, name := range outputNames {
		if name == "" {
			return 0, fmt.Errorf("outputNames[%d] is empty", i)
		}
	}
	return mlxTrainerEvaluateWithOutputs(t, inputs, outputNames)
}

func TrainerComputeMeanSquareGrads(t TrainerHandle, inputs []TensorInput, outputName string) (float32, error) {
	if t == 0 {
		return 0, fmt.Errorf("invalid trainer handle; create the trainer successfully before computing gradients")
	}
	if outputName == "" {
		return 0, fmt.Errorf("output name is required; pass a declared program output such as \"x_hidden\"")
	}
	return mlxTrainerComputeMeanSquareGrads(t, inputs, outputName)
}

func TrainerEvaluatePerToken(t TrainerHandle, inputs []TensorInput) ([]float32, error) {
	if t == 0 {
		return nil, fmt.Errorf("invalid trainer handle; create the trainer successfully before running evaluation")
	}
	return mlxTrainerEvaluatePerToken(t, inputs)
}

func TrainerEvaluateLoRA(t TrainerHandle, inputs []TensorInput, rank, steps int, lr float32) (float32, error) {
	if t == 0 {
		return 0, fmt.Errorf("invalid trainer handle; create the trainer successfully before running LoRA TTT evaluation")
	}
	if rank <= 0 {
		return 0, fmt.Errorf("invalid LoRA rank %d; pass a positive rank", rank)
	}
	if steps < 0 {
		return 0, fmt.Errorf("invalid LoRA step count %d; pass a non-negative step count", steps)
	}
	return mlxTrainerEvaluateLoRA(t, inputs, rank, steps, lr)
}

func TrainerSetLRScale(t TrainerHandle, lrScale float32) {
	if t == 0 {
		return
	}
	mlxTrainerSetLRScale(t, lrScale)
}

func TrainerSetQAT(t TrainerHandle, mode string) error {
	if t == 0 {
		return fmt.Errorf("invalid trainer handle; create the trainer successfully before configuring QAT")
	}
	switch mode {
	case "", "none", "int8", "int6":
	default:
		return fmt.Errorf("invalid QAT mode %q; expected \"none\", \"int8\", or \"int6\"", mode)
	}
	return mlxTrainerSetQAT(t, mode)
}

func TrainerDestroy(t TrainerHandle) {
	if t == 0 {
		return
	}
	mlxTrainerDestroy(t)
}

func TrainerNumWeights(t TrainerHandle) (int, error) {
	if t == 0 {
		return 0, fmt.Errorf("invalid trainer handle; create the trainer before querying weights")
	}
	n := mlxTrainerNumWeights(t)
	if n < 0 {
		return 0, fmt.Errorf("mlx_ir_trainer_num_weights failed")
	}
	return n, nil
}

func TrainerWeightSize(t TrainerHandle, weightIdx int) (int, error) {
	if t == 0 {
		return 0, fmt.Errorf("invalid trainer handle; create the trainer before querying weight sizes")
	}
	if weightIdx < 0 {
		return 0, fmt.Errorf("invalid weight index %d; pass a non-negative index returned by TrainerNumWeights", weightIdx)
	}
	sz := mlxTrainerWeightSize(t, weightIdx)
	if sz < 0 {
		return 0, fmt.Errorf("mlx_ir_trainer_weight_size failed")
	}
	return sz, nil
}

func TrainerReadWeight(t TrainerHandle, weightIdx int, out []float32) error {
	if t == 0 {
		return fmt.Errorf("invalid trainer handle; create the trainer before reading weights")
	}
	if weightIdx < 0 {
		return fmt.Errorf("invalid weight index %d; pass a non-negative index returned by TrainerNumWeights", weightIdx)
	}
	if len(out) == 0 {
		return fmt.Errorf("output buffer is empty; allocate a float32 slice sized by TrainerWeightSize before reading weights")
	}
	if mlxTrainerReadWeight(t, weightIdx, out) != 0 {
		return fmt.Errorf("mlx_ir_trainer_read_weight failed")
	}
	return nil
}

func TrainerReadGrad(t TrainerHandle, weightIdx int, out []float32) error {
	if t == 0 {
		return fmt.Errorf("invalid trainer handle; create the trainer before reading gradients")
	}
	if weightIdx < 0 {
		return fmt.Errorf("invalid weight index %d; pass a non-negative index returned by TrainerNumWeights", weightIdx)
	}
	if len(out) == 0 {
		return fmt.Errorf("output buffer is empty; allocate a float32 slice sized by TrainerWeightSize before reading gradients")
	}
	if mlxTrainerReadGrad(t, weightIdx, out) != 0 {
		return fmt.Errorf("mlx_ir_trainer_read_grad failed")
	}
	return nil
}

func TrainerSetWeight(t TrainerHandle, weightIdx int, data []float32) error {
	if t == 0 {
		return fmt.Errorf("invalid trainer handle; create the trainer before writing weights")
	}
	if weightIdx < 0 {
		return fmt.Errorf("invalid weight index %d; pass a non-negative index returned by TrainerNumWeights", weightIdx)
	}
	if len(data) == 0 {
		return fmt.Errorf("data slice is empty; SetWeight requires a fully-populated float32 buffer")
	}
	expected, err := TrainerWeightSize(t, weightIdx)
	if err != nil {
		return fmt.Errorf("TrainerSetWeight: query size: %w", err)
	}
	if len(data) != expected {
		return fmt.Errorf("TrainerSetWeight: weight %d expects %d floats, got %d", weightIdx, expected, len(data))
	}
	if mlxTrainerSetWeight(t, weightIdx, data) != 0 {
		return fmt.Errorf("mlx_ir_trainer_set_weight failed")
	}
	return nil
}

func TrainerReadOutput(t TrainerHandle, name string, shape []int) ([]float32, error) {
	if t == 0 {
		return nil, fmt.Errorf("invalid trainer handle; create the trainer before reading named outputs")
	}
	if name == "" {
		return nil, fmt.Errorf("output name is required; pass a declared program output such as \"loss\"")
	}
	elemCount := 1
	for i, dim := range shape {
		if dim <= 0 {
			return nil, fmt.Errorf("invalid output shape[%d]=%d", i, dim)
		}
		elemCount *= dim
	}
	out := make([]float32, elemCount)
	if err := mlxTrainerReadOutput(t, name, out); err != nil {
		return nil, err
	}
	return out, nil
}

// TrainerReadCachedOutput reads an output retained by the completed training
// step without flushing a submitted lookahead step. It is intentionally narrow:
// callers must have configured the output with TrainerSetStepOutputNames.
func TrainerReadCachedOutput(t TrainerHandle, name string, shape []int) ([]float32, error) {
	if t == 0 {
		return nil, fmt.Errorf("invalid trainer handle; create the trainer before reading cached outputs")
	}
	if name == "" {
		return nil, fmt.Errorf("output name is required; pass a configured training-step output")
	}
	elemCount := 1
	for i, dim := range shape {
		if dim <= 0 {
			return nil, fmt.Errorf("invalid output shape[%d]=%d", i, dim)
		}
		elemCount *= dim
	}
	out := make([]float32, elemCount)
	if err := mlxTrainerReadCachedOutput(t, name, out); err != nil {
		return nil, err
	}
	return out, nil
}

func EvalProgramOutput(program *Program, weightHandles []int64, inputs []TensorInput, outputName string) ([]float32, error) {
	if program == nil || program.handle == 0 {
		return nil, fmt.Errorf("invalid GPU program; create and populate a gpu.Program before evaluating outputs")
	}
	if len(weightHandles) == 0 {
		return nil, fmt.Errorf("no weight handles; upload weights with gpu.FromData before evaluating outputs")
	}
	if program.nWeights != len(weightHandles) {
		return nil, fmt.Errorf("program weight mismatch: program=%d weights=%d", program.nWeights, len(weightHandles))
	}
	if outputName == "" {
		return nil, fmt.Errorf("output name is required")
	}
	return evalProgramOutput(program, weightHandles, inputs, outputName)
}

func EvalProgramOutputs(program *Program, weightHandles []int64, inputs []TensorInput, outputNames []string, outputSizes []int) (map[string][]float32, error) {
	if program == nil || program.handle == 0 {
		return nil, fmt.Errorf("invalid GPU program; create and populate a gpu.Program before evaluating outputs")
	}
	if len(weightHandles) == 0 {
		return nil, fmt.Errorf("no weight handles; upload weights with gpu.FromData before evaluating outputs")
	}
	if program.nWeights != len(weightHandles) {
		return nil, fmt.Errorf("program weight mismatch: program=%d weights=%d", program.nWeights, len(weightHandles))
	}
	if len(outputNames) == 0 || len(outputNames) != len(outputSizes) {
		return nil, fmt.Errorf("outputNames and outputSizes must be non-empty and same length")
	}
	for i, name := range outputNames {
		if name == "" {
			return nil, fmt.Errorf("output name[%d] is empty", i)
		}
		if outputSizes[i] <= 0 {
			return nil, fmt.Errorf("output size[%d]=%d must be > 0", i, outputSizes[i])
		}
	}
	return evalProgramOutputs(program, weightHandles, inputs, outputNames, outputSizes)
}

// EvalProgramHandleOutputs evaluates named outputs while binding selected
// inputs and retaining all outputs as GPU array handles. Returned handles are
// caller-owned and must be released with FreeHandle or FreeHandles.
func EvalProgramHandleOutputs(program *Program, weightHandles []int64, inputs []TensorInput, handleInputs []HandleInput, outputNames []string) (map[string]int64, error) {
	if program == nil || program.handle == 0 {
		return nil, fmt.Errorf("invalid GPU program")
	}
	if len(weightHandles) == 0 || program.nWeights != len(weightHandles) {
		return nil, fmt.Errorf("program weight mismatch: program=%d weights=%d", program.nWeights, len(weightHandles))
	}
	if len(inputs) == 0 || len(handleInputs) == 0 || len(outputNames) == 0 {
		return nil, fmt.Errorf("host inputs, handle inputs, and output names must be non-empty")
	}
	seenInputs := make(map[string]struct{}, len(handleInputs))
	for i, input := range handleInputs {
		if input.Name == "" || input.Handle <= 0 {
			return nil, fmt.Errorf("invalid handle input[%d]", i)
		}
		if _, ok := program.inputDecls[input.Name]; !ok {
			return nil, fmt.Errorf("handle input %q is not declared by the program", input.Name)
		}
		if _, duplicate := seenInputs[input.Name]; duplicate {
			return nil, fmt.Errorf("duplicate handle input %q", input.Name)
		}
		seenInputs[input.Name] = struct{}{}
	}
	outputSizes := make([]int, len(outputNames))
	for i, name := range outputNames {
		decl, ok := program.outputDecls[name]
		if !ok {
			return nil, fmt.Errorf("output %q is not declared by the program", name)
		}
		size, err := shapeElemCount(decl.Shape)
		if err != nil {
			return nil, fmt.Errorf("output %q shape: %w", name, err)
		}
		outputSizes[i] = size
	}
	handles, err := evalProgramHandleOutputs(program, weightHandles, inputs, handleInputs, outputNames)
	if err != nil {
		return nil, err
	}
	out := make(map[string]int64, len(outputNames))
	for i, name := range outputNames {
		setHandleSize(handles[i], outputSizes[i])
		out[name] = handles[i]
	}
	return out, nil
}

func TrainerSampleCategoricalOutput(t TrainerHandle, inputs []TensorInput, outputName string, rows, vocab int, temperature float32, seed uint64) ([]int32, error) {
	return trainerSampleCategoricalOutput(t, inputs, outputName, rows, vocab, temperature, seed, true)
}

func TrainerSampleCategoricalOutputEager(t TrainerHandle, inputs []TensorInput, outputName string, rows, vocab int, temperature float32, seed uint64) ([]int32, error) {
	return trainerSampleCategoricalOutput(t, inputs, outputName, rows, vocab, temperature, seed, false)
}

func trainerSampleCategoricalOutput(t TrainerHandle, inputs []TensorInput, outputName string, rows, vocab int, temperature float32, seed uint64, allowCompile bool) ([]int32, error) {
	if t == 0 {
		return nil, fmt.Errorf("invalid trainer handle; create the trainer before sampling named outputs")
	}
	if outputName == "" {
		return nil, fmt.Errorf("output name is required")
	}
	if rows <= 0 || vocab <= 0 {
		return nil, fmt.Errorf("invalid categorical output shape rows=%d vocab=%d", rows, vocab)
	}
	if temperature <= 0 {
		return nil, fmt.Errorf("categorical temperature must be > 0, got %g", temperature)
	}
	out := make([]int32, rows)
	if err := mlxTrainerSampleCategoricalOutput(t, inputs, outputName, rows, vocab, temperature, seed, allowCompile, out); err != nil {
		return nil, err
	}
	return out, nil
}

func TrainerCompileStatsSnapshot(t TrainerHandle) (TrainerCompileStats, error) {
	if t == 0 {
		return TrainerCompileStats{}, fmt.Errorf("invalid trainer handle; create the trainer before reading compile stats")
	}
	return mlxTrainerCompileStats(t)
}

func TrainerOptimizerStatsSnapshot(t TrainerHandle) (TrainerOptimizerStats, error) {
	if t == 0 {
		return TrainerOptimizerStats{}, fmt.Errorf("invalid trainer handle; create the trainer before reading optimizer stats")
	}
	return mlxTrainerOptimizerStats(t)
}

// TrainerStateSnapshotRead flushes the trainer and copies all active optimizer
// tensors and counters to host memory.
func TrainerStateSnapshotRead(t TrainerHandle) (TrainerStateSnapshot, error) {
	if t == 0 {
		return TrainerStateSnapshot{}, fmt.Errorf("invalid trainer handle; create the trainer before reading state")
	}
	stats, err := TrainerOptimizerStatsSnapshot(t)
	if err != nil {
		return TrainerStateSnapshot{}, err
	}
	count := mlxTrainerOptimizerStateCount(t)
	if count < 0 {
		return TrainerStateSnapshot{}, fmt.Errorf("mlx_ir_trainer_optimizer_state_count failed")
	}
	out := TrainerStateSnapshot{Optimizer: stats, Tensors: make([]TrainerOptimizerStateTensor, 0, count)}
	for i := 0; i < count; i++ {
		kind, weightIdx, shape, size, err := mlxTrainerOptimizerStateInfo(t, i)
		if err != nil {
			return TrainerStateSnapshot{}, err
		}
		data := make([]float32, size)
		if mlxTrainerReadOptimizerState(t, kind, weightIdx, data) != 0 {
			return TrainerStateSnapshot{}, fmt.Errorf("read optimizer state kind=%d weight=%d failed", kind, weightIdx)
		}
		out.Tensors = append(out.Tensors, TrainerOptimizerStateTensor{
			Kind: kind, WeightIndex: weightIdx, Shape: shape, Data: data,
		})
	}
	return out, nil
}

// TrainerStateSnapshotRestore replaces every active optimizer tensor and the
// trainer's step counters. The caller must validate the checkpoint's optimizer
// specification before invoking this function.
func TrainerStateSnapshotRestore(t TrainerHandle, snapshot TrainerStateSnapshot) error {
	if t == 0 {
		return fmt.Errorf("invalid trainer handle; create the trainer before restoring state")
	}
	wantCount := mlxTrainerOptimizerStateCount(t)
	if wantCount < 0 {
		return fmt.Errorf("mlx_ir_trainer_optimizer_state_count failed")
	}
	if len(snapshot.Tensors) != wantCount {
		return fmt.Errorf("optimizer state tensor count mismatch: checkpoint=%d trainer=%d", len(snapshot.Tensors), wantCount)
	}
	want := make(map[[2]int][]int, wantCount)
	for i := 0; i < wantCount; i++ {
		kind, weightIdx, shape, _, err := mlxTrainerOptimizerStateInfo(t, i)
		if err != nil {
			return err
		}
		want[[2]int{int(kind), weightIdx}] = shape
	}
	seen := make(map[[2]int]struct{}, len(snapshot.Tensors))
	for _, state := range snapshot.Tensors {
		key := [2]int{int(state.Kind), state.WeightIndex}
		if _, ok := seen[key]; ok {
			return fmt.Errorf("duplicate optimizer state kind=%d weight=%d", state.Kind, state.WeightIndex)
		}
		seen[key] = struct{}{}
		wantShape, ok := want[key]
		if !ok {
			return fmt.Errorf("checkpoint optimizer state kind=%d weight=%d is not active in trainer", state.Kind, state.WeightIndex)
		}
		if len(wantShape) != len(state.Shape) {
			return fmt.Errorf("optimizer state kind=%d weight=%d rank mismatch: checkpoint=%v trainer=%v", state.Kind, state.WeightIndex, state.Shape, wantShape)
		}
		for i := range wantShape {
			if wantShape[i] != state.Shape[i] {
				return fmt.Errorf("optimizer state kind=%d weight=%d shape mismatch: checkpoint=%v trainer=%v", state.Kind, state.WeightIndex, state.Shape, wantShape)
			}
		}
		if len(state.Data) == 0 || shapeElemCountMust(state.Shape) != len(state.Data) {
			return fmt.Errorf("invalid optimizer state kind=%d weight=%d shape=%v data=%d", state.Kind, state.WeightIndex, state.Shape, len(state.Data))
		}
		if mlxTrainerSetOptimizerState(t, state) != 0 {
			return fmt.Errorf("restore optimizer state kind=%d weight=%d failed", state.Kind, state.WeightIndex)
		}
	}
	if mlxTrainerSetOptimizerCounters(t, snapshot.Optimizer) != 0 {
		return fmt.Errorf("restore optimizer counters failed")
	}
	return nil
}

func shapeElemCountMust(shape []int) int {
	if len(shape) == 0 {
		return 0
	}
	n := 1
	for _, dim := range shape {
		if dim <= 0 {
			return 0
		}
		n *= dim
	}
	return n
}

func TrainerBackwardTraceStatsSnapshot(t TrainerHandle) (TrainerBackwardTraceStats, error) {
	if t == 0 {
		return TrainerBackwardTraceStats{}, fmt.Errorf("invalid trainer handle; create the trainer before reading backward trace stats")
	}
	return mlxTrainerBackwardTraceStats(t)
}

func EvalProgramGradientsForOutput(program *Program, weightHandles []int64, inputs []TensorInput, outputName string) (float32, [][]float32, error) {
	if program == nil || program.handle == 0 {
		return 0, nil, fmt.Errorf("invalid GPU program; create and populate a gpu.Program before evaluating gradients")
	}
	if len(weightHandles) == 0 {
		return 0, nil, fmt.Errorf("no weight handles; upload weights with gpu.FromData before evaluating gradients")
	}
	if program.nWeights != len(weightHandles) {
		return 0, nil, fmt.Errorf("program weight mismatch: program=%d weights=%d", program.nWeights, len(weightHandles))
	}
	grads := make([][]float32, len(weightHandles))
	for i, handle := range weightHandles {
		size, ok := getHandleSize(handle)
		if !ok || size <= 0 {
			return 0, nil, fmt.Errorf("unknown size for weight handle %d", handle)
		}
		grads[i] = make([]float32, size)
	}
	loss, err := mlxEvalProgramGradientsForOutput(program, weightHandles, inputs, outputName, grads)
	if err != nil {
		return 0, nil, err
	}
	return loss, grads, nil
}
