package train

import (
	"fmt"

	"github.com/mrothroc/mixlab/data"
	"github.com/mrothroc/mixlab/internal/gridgen"
)

type resumeRunSetup struct {
	Scheduler trainingScheduler
	Steps     int
	StartStep int
	Loaded    *resumeLoadedState
}

func prepareResumeRun(cfg *ArchConfig, trainPattern, resumePath string, earlyStop *earlyStopState) (resumeRunSetup, error) {
	return prepareResumeWithSource(cfg, trainPattern, resumePath, earlyStop, nil)
}

func prepareResumeWithSource(cfg *ArchConfig, trainPattern, resumePath string, earlyStop *earlyStopState, generated gridgen.Identity) (resumeRunSetup, error) {
	scheduler, steps := buildTrainingScheduler(cfg.Training)
	if _, err := resumeScheduleFrom(cfg.Training, scheduler, steps); err != nil {
		return resumeRunSetup{}, fmt.Errorf("snapshot training schedule: %w", err)
	}
	setup := resumeRunSetup{Scheduler: scheduler, Steps: steps}
	if resumePath == "" {
		return setup, nil
	}
	manifest, err := resolveResumeManifest(resumePath)
	if err != nil {
		return resumeRunSetup{}, err
	}
	precision, err := trainingPrecision(cfg)
	if err != nil {
		return resumeRunSetup{}, err
	}
	if err := checkResumePrecision(manifest.Precision, precision); err != nil {
		return resumeRunSetup{}, err
	}
	if err := checkResumeConfigHash(cfg, manifest.ConfigHash); err != nil {
		return resumeRunSetup{}, err
	}
	var currentDatasetHash string
	if generated != nil {
		if manifest.Grid == nil {
			return resumeRunSetup{}, fmt.Errorf("missing generated grid checkpoint metadata")
		}
		if err := generated.Check(manifest.Grid.Generated); err != nil {
			return resumeRunSetup{}, err
		}
		currentDatasetHash = generated.Hash()
	} else {
		if manifest.Grid != nil && manifest.Grid.Generated != nil {
			return resumeRunSetup{}, fmt.Errorf("generated checkpoint requires explicit -generated-data and -generator-launcher on resume")
		}
		currentDatasetHash, err = resumeTrainingDatasetHash(cfg, trainPattern)
		if err != nil {
			return resumeRunSetup{}, fmt.Errorf("hash current training dataset: %w", err)
		}
	}
	if currentDatasetHash != manifest.DatasetHash {
		return resumeRunSetup{}, fmt.Errorf("training dataset does not match resumable checkpoint (checkpoint=%s current=%s)", manifest.DatasetHash, currentDatasetHash)
	}
	expected, epochSchedule := scheduler.(gridEpochSchedule)
	scheduler, steps, err = schedulerForResume(manifest.Schedule, cfg.Training.TotalSteps())
	if err != nil {
		return resumeRunSetup{}, err
	}
	if restored, ok := scheduler.(gridEpochSchedule); ok != epochSchedule || restored != expected {
		return resumeRunSetup{}, fmt.Errorf("checkpoint grid epoch schedule does not match training config")
	}
	if err := validateResumeStep(cfg, manifest, steps); err != nil {
		return resumeRunSetup{}, err
	}
	loaded, err := loadResumeState(manifest)
	if err != nil {
		return resumeRunSetup{}, fmt.Errorf("load resumable checkpoint: %w", err)
	}
	if !allFiniteState(loaded.Trainer) {
		return resumeRunSetup{}, fmt.Errorf("resumable checkpoint optimizer state contains non-finite values")
	}
	if err := earlyStop.restoreResumeSnapshot(manifest.EarlyStop); err != nil {
		return resumeRunSetup{}, err
	}
	setup.Scheduler = scheduler
	setup.Steps = steps
	setup.StartStep = manifest.GlobalStep
	setup.Loaded = &loaded
	return setup, nil
}

func checkResumeConfigHash(cfg *ArchConfig, saved string) error {
	current, err := resumeConfigHash(cfg)
	if err != nil {
		return fmt.Errorf("hash current config: %w", err)
	}
	if current != saved {
		return fmt.Errorf("training config does not match resumable checkpoint (checkpoint=%s current=%s)", saved, current)
	}
	return nil
}

func validateResumeStep(cfg *ArchConfig, manifest resumeManifest, steps int) error {
	if manifest.GlobalStep < steps {
		return nil
	}
	// A completed update is not a completed run when final grid validation is owed.
	if manifest.GlobalStep == steps && cfg.GridEnabled() && manifest.Grid != nil &&
		manifest.Grid.Version == 1 && manifest.Grid.ValidationPending {
		return nil
	}
	return fmt.Errorf("checkpoint is at step %d, at or after configured training steps %d; raise training.steps to extend", manifest.GlobalStep, steps)
}

func replayTrainingLoader(loader *data.Loader, steps, batchTokens, seqLen int) error {
	for step := 0; step < steps; step++ {
		if _, err := loader.NextBatchDetailed(batchTokens, seqLen); err != nil {
			return fmt.Errorf("replay loader batch %d/%d: %w", step+1, steps, err)
		}
	}
	return nil
}
