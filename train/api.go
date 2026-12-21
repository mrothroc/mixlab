package train

import (
	"fmt"
)

func RunArch(configPath, trainPattern string, opts TrainOptions) error {
	return runArch(configPath, trainPattern, opts)
}

func runArch(configPath, trainPattern string, opts TrainOptions) error {
	if configPath == "" {
		return fmt.Errorf("-config is required for arch mode; pass a JSON config file, e.g.: mixlab -mode arch -config examples/plain_3L.json -train 'data/train_*.bin'")
	}
	cfg, err := LoadArchConfig(configPath)
	if err != nil {
		return err
	}
	if cfg.Training.Distributed != nil {
		_, err := runTrain(cfg, trainPattern, opts)
		return err
	}
	if cfg.GridEnabled() {
		fmt.Printf("loaded grid config %q: channels=%d height=%d width=%d\n", cfg.Name, cfg.InputAdapter.Channels, cfg.InputAdapter.Height, cfg.InputAdapter.Width)
	} else {
		fmt.Printf("loaded config %q: model_dim=%d vocab_size=%d seq_len=%d blocks=%d\n",
			cfg.Name, cfg.ModelDim, cfg.VocabSize, cfg.SeqLen, len(cfg.Blocks))
	}
	batchSummary := fmt.Sprintf("batch_tokens=%d", cfg.Training.BatchTokens)
	if cfg.GridEnabled() {
		batchSummary = fmt.Sprintf("batch_size=%d", cfg.Training.BatchSize)
	}
	if fixed := cfg.Training.FixedLengthBucketBatchSize(); fixed > 0 {
		batchSummary = fmt.Sprintf("batch_size=%d max_batch_tokens=%d", fixed, cfg.Training.BatchTokens)
	}
	if len(cfg.Training.Phases) > 0 {
		fmt.Printf("  training: phases=%d steps=%d grad_clip=%g weight_decay=%g seed=%d %s\n",
			len(cfg.Training.Phases), cfg.Training.TotalSteps(), cfg.Training.GradClip, cfg.Training.WeightDecay,
			cfg.Training.Seed, batchSummary)
	} else {
		fmt.Printf("  training: steps=%d lr=%g grad_clip=%g weight_decay=%g seed=%d %s\n",
			cfg.Training.Steps, cfg.Training.LR, cfg.Training.GradClip, cfg.Training.WeightDecay,
			cfg.Training.Seed, batchSummary)
	}

	if trainPattern == "" {
		return fmt.Errorf("-train is required for arch mode; pass a glob pattern for data shards, e.g.: -train 'data/train_*.bin'")
	}

	var result TrainResult
	err = withTelemetryRuntime(opts, func(options TrainOptions) error {
		var runErr error
		result, runErr = runTrain(cfg, trainPattern, options)
		return runErr
	})
	if err != nil {
		return err
	}

	fmt.Println("\n=== ARCH RESULT ===")
	fmt.Println(result.FormatSummary())
	return nil
}

func RunArchRace(configsDir, trainPattern string, opts TrainOptions) error {
	if opts.generated() {
		return fmt.Errorf("generated training requires a single local arch run")
	}
	return withTelemetryRuntime(opts, func(opts TrainOptions) error {
		return runArchRace(configsDir, trainPattern, opts)
	})
}

func RunCount(configPath string) error {
	return runCount(configPath)
}

// RunValidate parses, validates, and builds the IR for one config without
// initializing MLX or requiring training data.
func RunValidate(configPath string) error {
	return runValidate(configPath)
}

func RunEvalMode(configPath, trainPattern, safetensorsLoad string) error {
	return runEvalMode(configPath, trainPattern, safetensorsLoad, "data")
}

func RunEvalModeWithLUT(configPath, trainPattern, safetensorsLoad, lutDir string) error {
	return runEvalMode(configPath, trainPattern, safetensorsLoad, lutDir)
}

// RunEvalModeWithOptions runs standalone evaluation with explicit split and
// classification output controls.
func RunEvalModeWithOptions(configPath, trainPattern, safetensorsLoad string, opts EvalModeOptions) error {
	return runEvalModeWithOptions(configPath, trainPattern, safetensorsLoad, opts)
}

func RunEvalLogprobs(configPath, trainPattern, safetensorsLoad, lutDir, logprobsOut string) error {
	return runEvalLogprobs(configPath, trainPattern, safetensorsLoad, lutDir, logprobsOut, "", "")
}

// RunEvalLogprobsAndRanks runs eval mode and writes per-token NLLs to
// logprobsOut (skipped if empty) and per-token target ranks to ranksOut
// (skipped if empty). At least one must be non-empty. When ranksOut is
// supplied, both outputs are derived from a single GPU pass over the
// validation set, so the position-aligned records share token IDs.
func RunEvalLogprobsAndRanks(configPath, trainPattern, safetensorsLoad, lutDir, logprobsOut, ranksOut string) error {
	return runEvalLogprobs(configPath, trainPattern, safetensorsLoad, lutDir, logprobsOut, ranksOut, "")
}

// RunEvalLogprobsRanksAndUncertainty runs eval mode and writes any requested
// per-token NLL, target-rank, and candidate uncertainty files. At least one
// output path must be non-empty. Rank and uncertainty outputs are derived from
// one logits pass per batch and align position-by-position with logprobs.
func RunEvalLogprobsRanksAndUncertainty(configPath, trainPattern, safetensorsLoad, lutDir, logprobsOut, ranksOut, uncertaintyOut string) error {
	return runEvalLogprobs(configPath, trainPattern, safetensorsLoad, lutDir, logprobsOut, ranksOut, uncertaintyOut)
}

// RunEvalExports is the general per-token export entry point. It runs eval
// mode and writes any combination of -logprobs-out, -ranks-out,
// -uncertainty-out, and -logits-out from a single GPU pass. At least one
// output path on exports must be non-empty. Records align position-by-position
// across files.
func RunEvalExports(configPath, trainPattern, safetensorsLoad, lutDir string, exports EvalExportOptions) error {
	return runEvalExports(configPath, trainPattern, safetensorsLoad, lutDir, exports)
}

func RunGenerate(configPath, safetensorsLoad string, maxTokens int, temperature float32, topK int, prompt string) error {
	return runGenerate(configPath, safetensorsLoad, maxTokens, temperature, topK, prompt)
}

func RunGenerateWithOptions(opts GenerateOptions) error {
	return runGenerateWithOptions(opts)
}

func RunGenerateDiffusion(configPath, safetensorsLoad string, maxTokens int, prompt string) error {
	return runGenerateDiffusion(configPath, safetensorsLoad, maxTokens, prompt)
}

func RunGenerateDiffusionWithOptions(opts GenerateDiffusionOptions) error {
	return runGenerateDiffusionWithOptions(opts)
}

func RunScoreDiffusionWithOptions(opts ScoreDiffusionOptions) error {
	return runScoreDiffusionWithOptions(opts)
}

func RunScoreElectraWithOptions(opts ScoreElectraOptions) error {
	return runScoreElectraWithOptions(opts)
}

func RunScoreEBMWithOptions(opts ScoreEBMOptions) error {
	return runScoreEBMWithOptions(opts)
}

func RunHiddenstats(configPath, trainPattern, safetensorsLoad, outputPath string) error {
	return runHiddenstats(configPath, trainPattern, safetensorsLoad, outputPath)
}

func RunPrepare(opts PrepareOptions) error {
	return runPrepare(opts)
}

func RunPreparePairsWithOptions(opts PreparePairsOptions) error {
	return runPreparePairsWithOptions(opts)
}

func RunSmoke() error {
	return runSmoke()
}

func MLXAvailable() bool {
	return mlxAvailable()
}

func (r TrainResult) FormatSummary() string {
	return r.formatSummary()
}
