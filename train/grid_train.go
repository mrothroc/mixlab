package train

import (
	"context"
	"fmt"
	"math"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"syscall"
	"time"

	"github.com/mrothroc/mixlab/arch"
	"github.com/mrothroc/mixlab/data"
	"github.com/mrothroc/mixlab/internal/gridgen"
)

// The grid driver owns record iteration and pixel metrics; optimizer execution,
// numerical protection, scheduling and checkpoint serialization remain shared.
func runGridTrain(cfg *ArchConfig, manifest string, opts TrainOptions) (TrainResult, error) {
	return runGridTrainWithStep(cfg, manifest, opts, nil)
}

// The step boundary is injectable for failure/replay tests without adding a
// production fault flag or mutating global trainer state.
func runGridTrainWithStep(cfg *ArchConfig, manifest string, opts TrainOptions, stepFn func(GPUTrainer, objectiveBatch, int, float32) (float32, error)) (result TrainResult, runErr error) {
	return runGridTrainWithHooks(cfg, manifest, opts, gridTrainHooks{step: stepFn})
}

type gridTrainHooks struct {
	step     func(GPUTrainer, objectiveBatch, int, float32) (float32, error)
	evaluate func(*ArchConfig, GPUTrainer, *data.GridDataset) (gridMetrics, error)
}

func runGridTrainWithHooks(cfg *ArchConfig, manifest string, opts TrainOptions, hooks gridTrainHooks) (result TrainResult, runErr error) {
	result = TrainResult{Name: cfg.Name, LastUnmaskedLoss: math.NaN()}
	recovery := newGridRecovery(opts.CheckpointDir)
	if err := validateRunTrainOptions(opts); err != nil {
		return result, err
	}
	if err := startTrainingPrecision(cfg, opts); err != nil {
		return result, err
	}
	initPath, err := gridWarmStartPath(cfg, opts)
	if err != nil {
		return result, err
	}
	if opts.DoFullEval || opts.managed != nil || opts.SWAStartOverride != nil || opts.SWADecayOverride != nil || opts.SWAIntervalOverride != nil || (opts.Quantize != "" && opts.Quantize != "none") {
		return result, fmt.Errorf("dense_regression does not yet support full BPB eval, managed training, SWA, or quantization")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	m, err := data.LoadDatasetManifest(manifest)
	if err != nil {
		return result, err
	}
	var val *data.GridDataset
	if _, ok := m.Splits["val"]; ok {
		val, err = data.OpenGridDataset(manifest, "val")
		if err != nil {
			return result, err
		}
		defer func() { _ = val.Close() }()
		if err = checkGridGeometry(cfg, val.Geometry, true); err != nil {
			return result, err
		}
	}
	ds, err := openGridSource(cfg, manifest, opts, val)
	if err != nil {
		return result, err
	}
	defer func() { _ = ds.Close() }()
	ctx := context.Background()
	if ds.generated != nil {
		var stop context.CancelFunc
		ctx, stop = signal.NotifyContext(ctx, os.Interrupt, syscall.SIGTERM)
		defer stop()
	}
	if val == nil && (cfg.Training.EarlyStop != nil || cfg.Training.TargetValLoss > 0) {
		return result, fmt.Errorf("dense_regression early stopping requires a val split")
	}
	prog, err := arch.BuildGridIRProgram(cfg, true)
	if err != nil {
		return result, err
	}
	shapes, err := computeWeightShapes(cfg)
	if err != nil {
		return result, err
	}
	memoryPlan, err := configureMLXMemoryLimits(cfg.Name)
	if err != nil {
		return result, err
	}
	stepFn := hooks.step
	if stepFn == nil {
		stepFn = func(tr GPUTrainer, b objectiveBatch, batchSize int, lr float32) (float32, error) {
			if e := submitPreparedStepGPU(tr, b, batchSize, 0, lr); e != nil {
				return 0, annotateGridMemoryError(e, "training submit", cfg, memoryPlan)
			}
			loss, e := tr.CollectLossGPU()
			return loss, annotateGridMemoryError(e, "training collect", cfg, memoryPlan)
		}
	}
	evaluate := hooks.evaluate
	if evaluate == nil {
		evaluate = evaluateGridDataset
	}
	preflight, err := gridMemoryPreflightEnabled(memoryPlan.DedicatedDevice)
	if err != nil {
		return result, err
	}
	stopper := newEarlyStopState(cfg.Training.EarlyStop)
	setup, err := prepareResumeWithSource(cfg, manifest, opts.Resume, stopper, ds.identity())
	if err != nil {
		return result, err
	}
	var weights [][]float32
	coldStats := len(cfg.GridSpatialNorms()) > 0 && initPath == ""
	if setup.Loaded != nil {
		var report gridLoadReport
		weights, report, err = loadGridCheckpoint(setup.Loaded.ModelPath, cfg, shapes, nil, setup.Loaded.Manifest.Optimizer.CommittedSteps == 0)
		coldStats = report.coldStats
		if err != nil {
			return result, err
		}
	} else if initPath != "" {
		var report gridLoadReport
		weights, report, err = loadGridWeights(initPath, cfg, shapes, cfg.Training.InitAllowMissing)
		if err != nil {
			return result, err
		}
		fmt.Printf("  [%s] warm start: loaded=%v new=%v unexpected=[]\n", cfg.Name, report.Loaded, report.New)
	}
	trainer, err := initGPUTrainer(prog, cfg, weights, opts.OptimizerOverride)
	if err != nil {
		return result, recovery.failure(annotateGridMemoryError(err, "initialization", cfg, memoryPlan))
	}
	defer func() {
		// Publish disk-only failure diagnostics before potentially expensive GPU
		// teardown. The checkpoint itself was saved at a completed boundary.
		if runErr != nil && ds.generated != nil {
			// The returned error includes bounded local worker diagnostics. Do
			// not persist a recipe's stderr in a portable recovery directory.
			runErr = recovery.reportFailure(runErr, "generated grid run failed; see local training log")
		} else {
			runErr = recovery.failure(runErr)
		}
		trainer.CloseTrainer()
	}()
	if setup.Loaded != nil {
		if err = restoreResumableTrainerState(trainer, *setup.Loaded); err != nil {
			return result, err
		}
	}
	progress, err := newTrainingProgressFile()
	if err != nil {
		return result, err
	}
	sched, steps := setup.Scheduler, setup.Steps
	batchSize := cfg.Training.BatchSize
	logEvery := opts.LogEvery
	if logEvery <= 0 {
		logEvery = 10
	}
	memLogEvery := effectiveTrainEvery(0, mlxMemLogEveryEnv, 0)
	clearCacheEvery := effectiveTrainEvery(0, mlxClearCacheEveryEnv, 0)
	valEvery := opts.ValEvery
	if valEvery <= 0 {
		valEvery = cfg.Training.ValEverySteps
	}
	if valEvery <= 0 {
		valEvery = 100
	}
	best := math.Inf(1)
	sampler, err := data.NewGridSampler(ds.Len(), ds.seed)
	if err != nil {
		return result, err
	}
	stopped := false
	if setup.Loaded != nil {
		best, stopped, err = restoreGridRunState(setup.Loaded.Manifest, sampler, shapes, batchSize, valEvery, ds.Geometry.Paired(), &result)
		if err != nil {
			return result, err
		}
	}
	var datasetHash string
	if opts.CheckpointDir != "" {
		switch {
		case setup.Loaded != nil:
			datasetHash = setup.Loaded.Manifest.DatasetHash
		case ds.generated != nil:
			datasetHash = ds.identity().Hash()
		default:
			datasetHash, err = data.GridDatasetIdentity(manifest)
			if err != nil {
				return result, err
			}
		}
	}
	bestArtifact, err := newGridBestArtifact(cfg, opts.CheckpointDir, datasetHash, setup.Loaded != nil)
	if err != nil {
		return result, err
	}
	validationPending := setup.Loaded == nil || setup.Loaded.Manifest.Grid.ValidationPending
	var bundleTime, validationTime time.Duration
	if ds.generated != nil && opts.Timing {
		defer func() {
			fmt.Printf("  [%s] generated grid timing: checkpoint_writes=%s validation=%s\n", cfg.Name, bundleTime.Round(time.Millisecond), validationTime.Round(time.Millisecond))
		}()
	}
	checkpoint := func(step int, dir string) (string, error) {
		started := time.Now()
		schedule, e := resumeScheduleFrom(cfg.Training, sched, steps)
		if e != nil {
			return "", e
		}
		ctx := resumableCheckpointContext{TrainPattern: manifest, Schedule: schedule, EarlyStop: stopper, DatasetHash: datasetHash, Grid: snapshotGridRun(sampler, shapes, best, result, valEvery, stopped, ds.Geometry.Paired())}
		ctx.Grid.ValidationPending = validationPending
		ctx.Grid.Generated = ds.identity()
		_, path, e := writeResumableCheckpoint(cfg, trainer, shapes, dir, step, ctx)
		bundleTime += time.Since(started)
		return path, e
	}
	checkpointOnCadence := func(step int) error {
		if opts.CheckpointDir != "" && opts.CheckpointEvery > 0 && step%opts.CheckpointEvery == 0 {
			_, e := checkpoint(step, opts.CheckpointDir)
			return e
		}
		return nil
	}
	if err = recovery.publish(setup.StartStep, func(dir string) (string, error) { return checkpoint(setup.StartStep, dir) }); err != nil {
		return result, err
	}
	if recovery != nil {
		fmt.Printf("  [%s] grid recovery: %s (rolling known-good bundle; cadence=%d steps)\n", cfg.Name, recovery.manifest, gridRecoveryEvery(opts.CheckpointEvery, valEvery))
	}
	if preflight && !stopped && setup.StartStep < steps {
		b, epoch, e := ds.probe(ctx, cfg, sampler, setup.StartStep)
		if e != nil {
			return result, e
		}
		if e = checkGridTrainingBatch(b); e != nil {
			return result, e
		}
		fmt.Printf("  [%s] %s\n", cfg.Name, gridMemoryDiagnostic("preflight-start", memoryPlan))
		if e = preflightGridTraining(trainer, shapes, b, setup.StartStep, gridBatchLR(sched, setup.StartStep, epoch)); e != nil {
			return result, annotateGridPreflightError(e, cfg, memoryPlan)
		}
		fmt.Printf("  [%s] %s (model and optimizer restored)\n", cfg.Name, gridMemoryDiagnostic("preflight-complete", memoryPlan))
	}
	save := func(path string) error {
		w, e := readTrainerWeights(trainer)
		if e != nil {
			return e
		}
		if e = os.MkdirAll(filepath.Dir(path), 0755); e != nil {
			return e
		}
		return exportSafetensors(path, cfg, shapes, w)
	}
	validate := func(step int) (bool, error) {
		if val == nil {
			return false, nil
		}
		start := time.Now()
		metrics, e := evaluate(cfg, trainer, val)
		validationTime += time.Since(start)
		if e != nil {
			return false, annotateGridMemoryError(e, "validation", cfg, memoryPlan)
		}
		if memLogEvery > 0 {
			fmt.Printf("  [%s] %s\n", cfg.Name, gridMemoryDiagnostic("validation", memoryPlan))
		}
		result.HasValLoss = true
		result.LastValLoss = metrics.Loss()
		fmt.Printf("  [%s] validation step=%d %s duration=%s\n", cfg.Name, step, metrics.String(cfg.DenseRegression.EffectiveMetricScale()), time.Since(start).Round(time.Millisecond))
		score := metrics.SelectionScore()
		if score < best {
			best = score
			if e = bestArtifact.save(cfg, trainer, shapes, best); e != nil {
				return false, e
			}
		}
		stop, reason := stopper.observe(step, score)
		if stop {
			fmt.Printf("  [%s] early stop: %s\n", cfg.Name, reason)
		}
		return stop || (cfg.Training.TargetValLoss > 0 && score <= cfg.Training.TargetValLoss), nil
	}
	finalValidationOnly := setup.Loaded != nil && setup.StartStep == steps
	// A new spatial norm has zero sigma until the first committed observation.
	if validationPending && !coldStats {
		stopped, err = validate(setup.StartStep)
		if err != nil {
			return result, err
		}
		validationPending = false
		if finalValidationOnly {
			if err = checkpointOnCadence(setup.StartStep); err != nil {
				return result, err
			}
		}
	}
	start := time.Now()
	var timing gridThroughput
	loaderSteps := steps
	if stopped {
		loaderSteps = setup.StartStep
	}
	var loader gridStream
	if setup.StartStep < loaderSteps {
		loader, err = ds.stream(ctx, cfg, sampler, setup.StartStep, loaderSteps)
		if err != nil {
			return result, err
		}
		defer func() {
			if e := loader.Close(); runErr == nil {
				runErr = e
			}
			if p, ok := loader.(*gridgen.Stream); ok {
				stats := p.Stats()
				fmt.Printf("  [%s] generated grid loader: peak_reordered=%d max_worker_rss=%.2fMiB\n", cfg.Name, stats.ReorderPeak, float64(stats.MaxWorkerRSS)/(1<<20))
			}
		}()
	}
	fmt.Printf("  [%s] dense regression: records=%d batch_size=%d grid=%dx%dx%d epochs are complete shuffled passes\n", cfg.Name, ds.Len(), batchSize, ds.Geometry.Channels, ds.Geometry.Height, ds.Geometry.Width)
	if g := ds.Geometry; g.Paired() {
		fmt.Printf("  [%s] paired_grid=%dx%dx%d response=%dx%d loss=%s\n", cfg.Name, g.PairedChannels, g.PairedHeight, g.PairedWidth, g.TargetHeight, g.TargetWidth, cfg.DenseRegression.Loss)
	}
	var frozen, running []string
	for _, shape := range shapes {
		if shape.IsBuffer {
			running = append(running, shape.Name)
		} else if shape.Frozen {
			frozen = append(frozen, shape.Name)
		}
	}
	if len(running) > 0 {
		fmt.Printf("  [%s] running_buffers=%d names=%v\n", cfg.Name, len(running), running)
	}
	fmt.Printf("  [%s] trainable_weights=%d frozen_or_unreachable=%d names=%v\n", cfg.Name, len(gridTrainableNames(shapes)), len(frozen), frozen)
	for step := setup.StartStep; step < steps && !stopped; step++ {
		stepStart := time.Now()
		logPhaseRates(trainer, sched, step, setup.StartStep, cfg.Name)
		waitStart := time.Now()
		b, epoch, e := loader.Next()
		dataWait := time.Since(waitStart)
		if e != nil {
			return result, e
		}
		if e = checkGridTrainingBatch(b); e != nil {
			return result, fmt.Errorf("grid step %d: %w", step, e)
		}
		tick := time.Now()
		lr := gridBatchLR(sched, step, epoch)
		loss, e := stepFn(trainer, objectiveBatch{grid: &b}, batchSize, lr)
		if e != nil {
			return result, fmt.Errorf("grid step %d: %w", step, e)
		}
		if math.IsNaN(float64(loss)) || math.IsInf(float64(loss), 0) {
			return result, fmt.Errorf("grid step %d: non-finite loss", step)
		}
		computeTime := time.Since(tick)
		// Only completed attempts advance replay, including skipped updates.
		if _, _, _, e = sampler.Next(batchSize); e != nil {
			return result, e
		}
		if step == 0 {
			result.FirstLoss = float64(loss)
		}
		result.LastLoss = float64(loss)
		stats, e := readOptimizerStats(trainer)
		if e != nil {
			return result, e
		}
		if e = progress.update(step, stats.CommittedSteps); e != nil {
			return result, e
		}
		if stats.LastStepSkipped {
			fmt.Printf("  [%s] step=%d optimizer update skipped: total=%d consecutive=%d\n", cfg.Name, step+1, stats.SkippedSteps, stats.ConsecutiveSkipped)
		}
		timing.observe(b.Count, dataWait, computeTime, time.Since(stepStart), step == setup.StartStep)
		if step == 0 || (step+1)%logEvery == 0 || step+1 == steps {
			rate, trainingRate, wallRate, waitPercent := timing.rates(time.Since(start))
			fmt.Printf("  [%s] step=%d/%d epoch=%d loss=%.7g lr=%g records/s=%.2f train_records/s=%.2f wall_records/s=%.2f data_wait=%.1f%% pixels/s=%.0f\n", cfg.Name, step+1, steps, epoch, float64(loss), lr, rate, trainingRate, wallRate, waitPercent, rate*float64(ds.Geometry.Height*ds.Geometry.Width))
			if opts.telemetry != nil {
				opts.telemetry.state.update(telemetryUpdate{
					Model: cfg.Name, Step: step + 1, TotalSteps: steps, Loss: float64(loss), HasLoss: true,
					ValLoss: result.LastValLoss, HasValLoss: result.HasValLoss, LR: lr,
					Objective: arch.ObjectiveDenseRegression, Elapsed: time.Since(start),
					Extra:          map[string]float64{"records_per_sec": rate, "train_records_per_sec": trainingRate, "wall_records_per_sec": wallRate, "data_wait_percent": waitPercent, "pixels_per_sec": rate * float64(ds.Geometry.Height*ds.Geometry.Width), "batch_size": float64(batchSize)},
					OptimizerSteps: stats.CommittedSteps, SkippedOptimizerSteps: stats.SkippedSteps,
					ConsecutiveSkipped: stats.ConsecutiveSkipped, OptimizerStepSkipped: stats.LastStepSkipped,
				})
				if e = opts.telemetry.writeSnapshot(false); e != nil {
					return result, e
				}
			}
			handleMLXMemoryControls(cfg.Name, step, memLogEvery, clearCacheEvery, opts.telemetry)
			if memLogEvery > 0 && (step == 0 || (step+1)%memLogEvery == 0 || step+1 == steps) {
				fmt.Printf("  [%s] %s\n", cfg.Name, gridMemoryDiagnostic("training", memoryPlan))
			}
		}
		// Publish before validation, which can also fail under memory pressure.
		firstObservation := coldStats && !stats.LastStepSkipped
		coldStats = coldStats && !firstObservation
		validationPending = coldStats || firstObservation || (step+1)%valEvery == 0 || step+1 == steps
		if recovery != nil && ((step+1)%gridRecoveryEvery(opts.CheckpointEvery, valEvery) == 0 || step+1 == steps) {
			if e = recovery.publish(step+1, func(dir string) (string, error) { return checkpoint(step+1, dir) }); e != nil {
				return result, e
			}
		}
		if validationPending && !coldStats {
			stopped, e = validate(step + 1)
			if e != nil {
				return result, e
			}
			validationPending = false
		}
		if e = checkpointOnCadence(step + 1); e != nil {
			return result, e
		}
	}
	if loader != nil {
		if err = loader.Close(); err != nil {
			return result, err
		}
	}
	if coldStats {
		return result, fmt.Errorf("spatial_batch_norm has no committed running statistics")
	}
	if opts.SafetensorsPath != "" {
		if err = save(opts.SafetensorsPath); err != nil {
			return result, err
		}
	}
	if finalValidationOnly {
		fmt.Printf("  [%s] finished from final-step bundle at step %d with pending validation; no training updates performed\n", cfg.Name, setup.StartStep)
	}
	result.Delta = result.FirstLoss - result.LastLoss
	result.Elapsed = time.Since(start)
	_, _, wallRate, _ := timing.rates(result.Elapsed)
	fmt.Printf("  [%s] grid complete: records=%d wall_records/s=%.2f elapsed=%s\n", cfg.Name, timing.allRecords, wallRate, result.Elapsed.Round(time.Millisecond))
	return result, nil
}
