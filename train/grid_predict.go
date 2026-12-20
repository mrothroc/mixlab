package train

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/mrothroc/mixlab/arch"
	"github.com/mrothroc/mixlab/data"
	"github.com/mrothroc/mixlab/gpu"
)

type PredictGridOptions struct {
	ConfigPath, SafetensorsLoad, Input, Output, Split string
	Features                                          []string // Optional qualified activation names, in readout order.
}

// visitGridPredictions uses a prediction-only program: no optimizer, target
// input, loss computation or mutation of checkpoint weights.
func visitGridPredictions(cfg *ArchConfig, checkpoint string, ds *data.GridDataset, visit func(data.GridBatch, []float32) error) error {
	p, err := arch.BuildGridIRProgram(cfg, false)
	if err != nil {
		return err
	}
	return visitGridOutputs(cfg, checkpoint, ds, p, func(b data.GridBatch, outputs map[string][]float32) error {
		return visit(b, outputs["predictions"])
	})
}

func visitGridOutputs(cfg *ArchConfig, checkpoint string, ds *data.GridDataset, p *arch.Program, visit func(data.GridBatch, map[string][]float32) error) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if checkpoint == "" {
		return fmt.Errorf("-safetensors-load is required")
	}
	if !cfg.GridEnabled() {
		return fmt.Errorf("grid prediction requires input_adapter.kind=grid")
	}
	if err := checkGridGeometry(cfg, ds.Geometry, false); err != nil {
		return err
	}
	policy, err := trainingPrecision(cfg)
	if err != nil {
		return err
	}
	fmt.Printf("  [%s] predict-grid %s\n", cfg.Name, policy)
	writeGridConvolutionContext(os.Stderr, cfg, policy)
	if _, err := configureMLXMemoryLimits(cfg.Name); err != nil {
		return err
	}
	names := make([]string, len(p.Outputs))
	sizes := make([]int, len(p.Outputs))
	for i, d := range p.Outputs {
		names[i], sizes[i] = d.Name, shapeProduct(d.Shape)
	}
	shapes, err := computeWeightShapes(cfg)
	if err != nil {
		return err
	}
	w, _, err := loadGridWeights(checkpoint, cfg, shapes, nil)
	if err != nil {
		return err
	}
	handles, err := uploadWeightHandles(shapes, w)
	if err != nil {
		return err
	}
	defer gpu.FreeHandles(handles)
	program, err := gpu.LowerIRProgram(p)
	if err != nil {
		return err
	}
	defer program.Destroy()
	bs := cfg.Training.BatchSize
	polarChecks := arch.GridPolarInputChecks(p)
	reader, err := data.NewGridBatchReader(ds, cfg.Training.GridLoader.EffectiveReadWorkers(bs))
	if err != nil {
		return err
	}
	defer func() { _ = reader.Close() }()
	b, err := data.NewGridBatch(ds.Geometry, bs)
	if err != nil {
		return err
	}
	ids := make([]int, bs)
	for start := 0; start < ds.Len(); start += bs {
		n := min(bs, ds.Len()-start)
		for j := 0; j < n; j++ {
			ids[j] = start + j
		}
		if err = reader.ReadInto(ids[:n], &b); err != nil {
			return err
		}
		inputs, err := makeGridInputs(p.Inputs, &b, polarChecks...)
		if err != nil {
			return err
		}
		out, err := evalGridOutputs(program, handles, inputs, names, sizes)
		if err != nil {
			return err
		}
		for i, name := range names {
			values := out[name]
			if len(values) != sizes[i] {
				return fmt.Errorf("grid output %q size mismatch: got %d, want %d", name, len(values), sizes[i])
			}
			for _, v := range values {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					return fmt.Errorf("non-finite grid prediction in %q", name)
				}
			}
		}
		if err = visit(b, out); err != nil {
			return err
		}
	}
	return nil
}

func evalGridOutputs(program *gpu.Program, handles []int64, inputs []gpu.TensorInput, names []string, sizes []int) (map[string][]float32, error) {
	if len(names) == 1 {
		// The single-output bridge writes straight into Go memory, avoiding a
		// second batch-sized host buffer for ordinary prediction and evaluation.
		values, err := gpu.EvalProgramOutput(program, handles, inputs, names[0])
		return map[string][]float32{names[0]: values}, err
	}
	return gpu.EvalProgramOutputs(program, handles, inputs, names, sizes)
}

func RunPredictGrid(opts PredictGridOptions) error {
	if opts.ConfigPath == "" || opts.SafetensorsLoad == "" || opts.Input == "" || opts.Output == "" {
		return fmt.Errorf("predict-grid requires -config, -safetensors-load, -grid-in and -grid-out")
	}
	cfg, err := LoadArchConfig(opts.ConfigPath)
	if err != nil {
		return err
	}
	if !cfg.GridEnabled() {
		return fmt.Errorf("predict-grid requires a grid model")
	}
	p, err := arch.BuildGridPredictionProgram(cfg, opts.Features)
	if err != nil {
		return err
	}
	split := opts.Split
	if split == "" {
		split = "predict"
	}
	ds, err := data.OpenGridDataset(opts.Input, split)
	if err != nil {
		return err
	}
	defer func() { _ = ds.Close() }()
	// Publish a complete directory atomically, never overwrite prior predictions.
	if err = os.MkdirAll(filepath.Dir(opts.Output), 0755); err != nil {
		return err
	}
	if _, err = os.Lstat(opts.Output); !os.IsNotExist(err) {
		return fmt.Errorf("grid output must not already exist: %s", opts.Output)
	}
	tmp, err := os.MkdirTemp(filepath.Dir(opts.Output), ".grid-predict-")
	if err != nil {
		return err
	}
	defer func() { _ = os.RemoveAll(tmp) }()
	writer, err := newGridPredictionWriter(tmp, p.Outputs, opts.Features)
	if err != nil {
		return err
	}
	if err := visitGridOutputs(cfg, opts.SafetensorsLoad, ds, p, writer.writeBatch); err != nil {
		return err
	}
	if err := writer.writeIndexes(); err != nil {
		return err
	}
	return publishGridDirectory(tmp, opts.Output)
}

func writeGridNPY(path string, shape []int, values []float32) error {
	if shapeProduct(shape) != len(values) {
		return fmt.Errorf("npy shape mismatch")
	}
	parts := make([]string, len(shape))
	for j, n := range shape {
		parts[j] = fmt.Sprint(n)
	}
	header := fmt.Sprintf("{'descr': '<f4', 'fortran_order': False, 'shape': (%s,), }", strings.Join(parts, ", "))
	header += strings.Repeat(" ", (64-(10+len(header)+1)%64)%64) + "\n"
	buf := make([]byte, 10+len(header)+4*len(values))
	copy(buf, "\x93NUMPY\x01\x00")
	binary.LittleEndian.PutUint16(buf[8:10], uint16(len(header)))
	copy(buf[10:], header)
	for j, v := range values {
		binary.LittleEndian.PutUint32(buf[10+len(header)+4*j:], math.Float32bits(v))
	}
	return os.WriteFile(path, buf, 0644)
}

func runGridEval(cfg *ArchConfig, manifest, checkpoint string) error {
	ds, err := data.OpenGridDataset(manifest, "val")
	if err != nil {
		return err
	}
	defer func() { _ = ds.Close() }()
	if err = checkGridGeometry(cfg, ds.Geometry, true); err != nil {
		return err
	}
	m := gridMetrics{}
	if err = visitGridPredictions(cfg, checkpoint, ds, m.add); err != nil {
		return err
	}
	if m.Count == 0 {
		return fmt.Errorf("grid validation split has zero valid target values")
	}
	fmt.Println(m.String(cfg.DenseRegression.EffectiveMetricScale()))
	return nil
}
