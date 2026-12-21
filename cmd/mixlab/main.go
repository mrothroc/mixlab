package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"runtime"
	"runtime/pprof"
	"strings"

	"github.com/mrothroc/mixlab/logits"
	"github.com/mrothroc/mixlab/train"
)

func main() {
	mode := flag.String("mode", "arch", "run mode: smoke, validate, arch, arch_race, prepare, prepare-pairs, count, optimizer-report, inspect-contract, eval, hiddenstats, generate, generate-diffusion, score-diffusion, score-electra, score-ebm, predict-grid, export-torch-state, export-hf, parity (training configs may set training.target_val_loss for early stopping)")
	configPath := flag.String("config", "", "path to architecture JSON config")
	contractProfile := flag.String("contract-profile", "native-full", "inspection profile: native-full or native-ttt-stateful (batch one, token one, offset zero)")
	contractRequire := flag.String("contract-require", "", "optional contract requirement: complete, streaming, refinement, save-restore, or clone")
	gridIn := flag.String("grid-in", "", "grid dataset manifest for predict-grid (include per-record vectors when vector_dim > 0)")
	gridOut := flag.String("grid-out", "", "new prediction output directory for predict-grid")
	gridSplit := flag.String("grid-split", "predict", "manifest split for predict-grid")
	gridFeatures := flag.String("grid-features", "", "also save frozen spatial features from these comma-separated block.output names (predict-grid only)")
	exportMap := flag.String("export-map", "", "declarative logical-weight map for export-torch-state")
	workerSocket := flag.String("worker-control-socket", "", "private hosting socket (internal managed-worker mode only)")
	workerFD := flag.Int("worker-session-fd", -1, "inherited one-use session descriptor (internal managed-worker mode only)")
	configsDir := flag.String("configs", "", "directory of JSON configs (for arch_race mode)")
	trainPattern := flag.String("train", "", "glob pattern for training data shards")
	generated := flag.String("generated-data", "", "local generated paired-grid descriptor (arch; -train supplies fixed validation)")
	launcher := flag.String("generator-launcher", "", "explicitly execute the trusted local generator in this launcher file (arch only)")
	valPattern := flag.String("val", "", "explicit evaluation shard glob; eval mode only, overrides legacy -train-derived validation glob")
	safetensorsPath := flag.String("safetensors", "", "export weights to safetensors file after training")
	safetensorsLoad := flag.String("safetensors-load", "", "load weights from safetensors file for a warm start, eval, generation, or export")
	resume := flag.String("resume", "", "resume training from a complete checkpoint directory, manifest, or companion file")
	quantize := flag.String("quantize", "none", "weight quantization mode: none, int8, int6")
	quantMethod := flag.String("quant-method", "quantile", `quantization clipping method: "quantile" or "sdclip"`)
	quantK := flag.Float64("quant-k", 12.85, "SDClip k for matrix weights")
	quantKEmbed := flag.Float64("quant-k-embed", 20.0, "SDClip k for embedding weights")
	flagFullEval := flag.Bool("eval", false, "run full validation BPB evaluation after training")
	lutDir := flag.String("lut-dir", "data", "directory containing BPB lookup tables (bytes_per_token.bin, etc.)")
	checkpointDir := flag.String("checkpoint-dir", "", "directory for periodic safetensors checkpoints")
	checkpointEvery := flag.Int("checkpoint-every", 0, "save a checkpoint every N training steps (0 disables periodic snapshots; grid recovery uses validation cadence)")
	logEvery := flag.Int("log-every", 0, "print progress every N training steps (0 uses default; MIXLAB_LOG_EVERY overrides)")
	valEvery := flag.Int("val-every", 0, "run validation every N training steps (0 uses default; MIXLAB_VAL_EVERY overrides)")
	evalAfterTrain := flag.Bool("eval-after-train", false, "run full validation BPB evaluation after training; clearer alias for -eval")
	swaStart := flag.Int("swa-start", 0, "override training.swa_start: step at which SWA/EMA accumulation starts; 0 disables")
	swaDecay := flag.Float64("swa-decay", 0.999, "override training.swa_decay: EMA decay for averaged weights")
	swaInterval := flag.Int("swa-interval", 10, "override training.swa_interval: update cadence for SWA/EMA accumulation")
	timing := flag.Bool("timing", false, "print per-step timing breakdown")
	maxTokens := flag.Int("max-tokens", 256, "maximum number of tokens to generate (generate mode)")
	temperature := flag.Float64("temperature", 0.8, "sampling temperature (generate mode); 0 selects greedy decoding")
	topK := flag.Int("top-k", 40, "top-k sampling cutoff (generate mode)")
	numSamples := flag.Int("num-samples", 1, "number of causal sequences to generate in one process")
	genBatch := flag.Int("gen-batch", 1, "causal sequences evaluated concurrently; 1 preserves sequential generation")
	genSeed := flag.Int64("gen-seed", 0, "generation RNG seed; 0 uses training.seed")
	bosTokenID := flag.Int("bos-token-id", -1, "BOS token id fallback for export-hf when tokenizer metadata does not declare one")
	eosTokenID := flag.Int("eos-token-id", -1, "EOS token id for causal generation or export-hf; -1 disables generation stopping when no sequence vocabulary is supplied")
	padTokenID := flag.Int("pad-token-id", -1, "PAD token id fallback for export-hf when tokenizer metadata does not declare one")
	generateOut := flag.String("generate-out", "", "write causal generation records, one sample per line")
	grammarTable := flag.String("grammar-table", "", "versioned token-DFA JSON table for constrained causal generation")
	grammarPath := flag.String("grammar", "", "GBNF grammar file for constrained causal generation")
	grammarString := flag.String("grammar-string", "", "inline GBNF grammar for constrained causal generation")
	grammarPromptMode := flag.String("grammar-prompt-mode", "consume", "grammar prompt handling: consume or ignore")
	grammarOnIncomplete := flag.String("grammar-on-incomplete", "error", "incomplete grammar policy at generation limits: error or skip")
	grammarMaxAttempts := flag.Int("grammar-max-attempts", 0, "maximum total attempts with -grammar-on-incomplete=skip; 0 uses 4*num-samples")
	diffusionStepsPerBlock := flag.Int("diffusion-steps-per-block", 0, "override training.diffusion.steps_per_block for generate-diffusion (0 uses config)")
	diffusionConfidenceThreshold := flag.Float64("diffusion-confidence-threshold", 0, "override training.diffusion.confidence_threshold for generate-diffusion when explicitly set")
	diffusionCommitFloor := flag.Int("diffusion-commit-floor", 0, "override training.diffusion.commit_floor for generate-diffusion (0 uses config)")
	diffusionTemperature := flag.Float64("diffusion-temperature", 0, "diffusion sampling temperature; 0 keeps deterministic argmax")
	diffusionTopK := flag.Int("diffusion-top-k", 0, "diffusion top-k sampling cutoff when -diffusion-temperature > 0; 0 disables cutoff")
	diffusionTraceOut := flag.String("diffusion-trace-out", "", "write generate-diffusion sampler telemetry as JSONL")
	scoreIn := flag.String("score-in", "", "JSONL token-id sequences or pairs to score (score modes)")
	scoreOut := flag.String("score-out", "", "JSONL output path for score mode results")
	scoreMode := flag.String("score-mode", "block_causal", "diffusion scoring mode: block_causal")
	scoreSkipFirst := flag.Int("score-skip-first", 0, "globally skip the first N tokens when scoring JSONL token sequences")
	scorePositionBatch := flag.Int("score-position-batch", 0, "masked positions per diffusion or score-ebm full-sequence PLL scoring forward; <=0 auto-selects a memory-bounded value")
	scoreBatch := flag.Int("score-batch", 0, "sequence rows per ELECTRA detector or score-ebm non-full-seq scoring forward; <=0 uses a conservative default")
	scoreEmitTokenEnergy := flag.Bool("score-emit-token-energy", false, "include per-token energy values in score-ebm output for differing-span native energy configs")
	scorePLLAggregation := flag.String("score-pll-aggregation", "config", "score-ebm scorer PLL aggregation: config, full_seq, differing_span, or dependent_window")
	scorePLLWindow := flag.Int("score-pll-window", 0, "context window K for score-ebm -score-pll-aggregation=dependent_window")
	scorePLLAttributionDump := flag.String("score-pll-attribution-dump", "", "write score-ebm PLL per-token attribution JSONL for pair records")
	scorePLLSkipTokenIDs := flag.String("score-pll-skip-token-ids", "", "comma-separated token IDs to skip for score-ebm PLL; mlm_mask_token_id is always skipped")
	prompt := flag.String("prompt", "", "prompt for generate mode, e.g. token_ids:0,1,2")
	sequenceVocab := flag.String("sequence-vocab", "", "versioned nucleotide vocabulary artifact for native sequence string I/O")
	logprobsOut := flag.String("logprobs-out", "", "write per-token eval NLLs to a binary file (eval mode)")
	ranksOut := flag.String("ranks-out", "", "write per-token target ranks to a binary file (eval mode); can be combined with -logprobs-out for a single eval pass")
	uncertaintyOut := flag.String("uncertainty-out", "", "write per-token uncertainty metrics (top-1 prob, entropy, margin) to a binary file (eval mode); can be combined with -logprobs-out and -ranks-out for a single eval pass")
	logitsOut := flag.String("logits-out", "", "write per-token full-vocab logits to a binary file (eval mode); can be combined with -logprobs-out, -ranks-out, -uncertainty-out for a single eval pass")
	logitsDType := flag.String("logits-dtype", "float16", "on-disk dtype for -logits-out: float16 (default) or float32")
	logitsForm := flag.String("logits-form", "raw", "encoding for -logits-out rows: raw (default) or logprobs (log_softmax)")
	valBatches := flag.Int("val-batches", 0, "classification eval batch cap; 0 evaluates the full labeled split")
	classificationOut := flag.String("classification-out", "", "write standalone classification eval labels, predictions, and logits as JSONL")
	hfDir := flag.String("hf", "", "Hugging Face export directory to compare against native inference (parity mode)")
	parityThreshold := flag.Float64("threshold", 0.05, "maximum allowed native-vs-HF mean NLL difference (parity mode)")
	parityLossThreshold := flag.Float64("parity-loss-threshold", 0.05, "maximum allowed native-vs-HF mean NLL difference; clearer alias for -threshold")
	maxLogitDiff := flag.Float64("max-logit-diff", 1e-3, "maximum allowed native-vs-HF absolute logit difference on the sampled rows; <=0 disables (parity mode)")
	parityLogitTokens := flag.Int("parity-logit-tokens", 0, "number of token pairs to sample for logit comparison; rounded up to full eval batches, 0 uses one batch (parity mode)")
	parityPython := flag.String("parity-python", "", "Python interpreter for the HF parity checker; defaults to HF_PARITY_PYTHON or python3 (parity mode)")

	// profiling flags
	cpuProfile := flag.String("cpuprofile", "", "write CPU profile to file")
	memProfile := flag.String("memprofile", "", "write memory profile to file")
	pprofAddr := flag.String("pprof-addr", "", "serve live pprof and Mixlab telemetry HTTP endpoints on this address, e.g. 127.0.0.1:6060")
	telemetryOut := flag.String("telemetry-out", "", "write periodic Mixlab telemetry snapshots as JSONL")

	// prepare mode flags
	prepInput := flag.String("input", "", "input text file, JSONL, or directory (prepare mode)")
	prepInputFormat := flag.String("input-format", "text", "prepare input representation: text, fasta, continuous, codebooks, or grid")
	prepOutput := flag.String("output", "", "legacy output path for prepare, export-hf, or hiddenstats; prefer mode-specific output aliases in new scripts")
	prepareOutputDir := flag.String("prepare-output-dir", "", "output directory for shards; clearer alias for -output in prepare mode")
	exportDir := flag.String("export-dir", "", "output directory for export-hf or export-torch-state")
	hiddenstatsOut := flag.String("hiddenstats-out", "", "output file for hiddenstats mode; clearer alias for -output")
	prepVocabSize := flag.Int("vocab-size", 1024, "BPE vocabulary size (prepare mode)")
	prepValSplit := flag.Float64("val-split", 0.1, "fraction of tokens for validation (prepare mode)")
	prepTokenizerPath := flag.String("tokenizer-path", "", "path to tokenizer.json for prepare reuse, GBNF generation, or export-hf bundling")
	prepWWMCompatibleTokenizer := flag.Bool("wwm-compatible-tokenizer", false, "train or validate a tokenizer with reliable whole-word boundaries (prepare mode)")
	prepTextField := flag.String("text-field", "text", "JSON field for text in JSONL (prepare mode)")
	prepLabelField := flag.String("label-field", "", "JSON integer-label field; emits labeled classification shards (prepare mode)")
	prepLabelFile := flag.String("label-file", "", "label TSV: FASTA id<TAB>label or continuous row_index<TAB>label (prepare mode)")
	prepContinuousModality := flag.String("continuous-modality", "continuous", "manifest modality identifier for continuous arrays (prepare mode)")
	prepCodebookVocabSize := flag.Int("codebook-vocab-size", 0, "exclusive upper bound for every codebook ID (prepare codebooks mode)")
	prepCodebookModality := flag.String("codebook-modality", "audio", "manifest modality identifier for codebook arrays (prepare mode)")
	prepLengthFile := flag.String("length-file", "", "optional row_index<TAB>valid_length TSV for continuous or codebook arrays (prepare mode)")
	prepFramePerRecord := flag.Bool("frame-per-record", false, "preserve each text/JSONL record as one BOS/EOS/PAD-framed training row")
	prepRecordSeqLen := flag.Int("record-seq-len", 0, "fixed row length for -frame-per-record")
	prepRecordPADID := flag.Int("record-pad-id", -1, "PAD token ID for -frame-per-record")
	prepRecordBOSID := flag.Int("record-bos-id", -1, "BOS token ID for -frame-per-record")
	prepRecordEOSID := flag.Int("record-eos-id", -1, "EOS token ID for -frame-per-record")
	prepRecordOverflow := flag.String("record-overflow", "error", "overlong record policy: error, drop, or truncate")
	prepCharVocabSize := flag.Int("char-vocab-size", 0, "write tokenizer-level char_features.bin with this char vocab size; 0 disables (prepare mode)")
	prepCharMaxPerToken := flag.Int("char-max-per-token", 16, "fixed char feature slots per token when -char-vocab-size is enabled (prepare mode)")
	prepMinimalPairOut := flag.String("minimal-pair-out", "", "write corpus-derived minimal-pair JSONL to this path (prepare mode)")
	prepMinimalPairCorruptions := flag.String("minimal-pair-corruptions", "agreement,attractor,word_order", "comma-separated minimal-pair corruption families (prepare mode)")
	prepMinimalPairWeights := flag.String("minimal-pair-weights", "", "minimal-pair family weights as JSON object or family=value list (prepare mode)")
	prepMinimalPairMorphology := flag.String("minimal-pair-morphology", "induced", "minimal-pair morphology source: induced (prepare mode)")
	prepMinimalPairMaxPairs := flag.Int("minimal-pair-max-pairs", 0, "maximum generated minimal pairs; 0 lets prepare choose from input size (prepare mode)")
	prepMinimalPairSeed := flag.Int("minimal-pair-seed", 1234, "deterministic seed for minimal-pair generation (prepare mode)")
	prepMinimalPairReportOut := flag.String("minimal-pair-report-out", "", "write minimal-pair generation report JSON (prepare mode)")
	prepMinimalPairSampleOut := flag.String("minimal-pair-sample-out", "", "write auditable minimal-pair sample JSONL (prepare mode)")
	prepMinimalPairSampleCount := flag.Int("minimal-pair-sample-count", 20, "maximum minimal-pair audit samples to write (prepare mode)")
	pairIn := flag.String("pair-in", "", "minimal-pair or invariance-pair JSONL input for prepare-pairs mode")
	pairOut := flag.String("pair-out", "", "compiled pair binary output for prepare-pairs mode; omit to validate only")
	pairMaxLen := flag.Int("pair-max-len", 0, "maximum clean/corrupt token length for prepare-pairs; 0 uses config seq_len when -config is provided")
	prepNucleotideAlphabet := flag.String("nucleotide-alphabet", "dna", "FASTA alphabet: dna or rna (prepare mode)")
	prepNucleotideAmbiguous := flag.String("nucleotide-ambiguous-symbols", "N", "IUPAC ambiguity symbols included in the FASTA vocabulary")
	prepNucleotideInvalidPolicy := flag.String("nucleotide-invalid-symbol-policy", "error", "FASTA invalid-symbol policy: error, map_to_n, or skip")
	prepNucleotideFraming := flag.String("nucleotide-framing", "record", "FASTA shard layout: record or stream (prepare mode)")
	prepNucleotideStreamSeparator := flag.String("nucleotide-stream-separator", "eos", "separator between FASTA contigs in stream mode: eos or none")

	showVersion := flag.Bool("version", false, "print the build version, commit, and build time, then exit")

	flag.Usage = func() {
		printUsage(os.Stderr, requestedHelpMode(os.Args[1:]))
	}
	flag.Parse()

	// Answered before any mode dispatch or GPU probing so it works on a broken
	// install and needs no -mode.
	if *showVersion {
		fmt.Println(versionString())
		return
	}
	providedFlags := providedFlagSet()
	if providedFlags["generated-data"] || providedFlags["generator-launcher"] {
		if *mode != "arch" || *generated == "" || *launcher == "" {
			must(fmt.Errorf("generated training requires -mode arch and both -generated-data and -generator-launcher"))
		}
	}
	if providedFlags["grid-features"] && *mode != "predict-grid" {
		must(fmt.Errorf("-grid-features requires -mode predict-grid"))
	}
	if *mode == "worker-probe" {
		must(validateProbeFlags(providedFlags, flag.Args()))
		must(train.RunWorkerProbe(os.Stdout))
		return
	}
	if *mode == "worker-plan" {
		must(validateProbeFlags(providedFlags, flag.Args()))
		must(train.RunWorkerPlan(os.Stdin, os.Stdout))
		return
	}
	if *mode == "worker-learner-probe" {
		must(validateProbeFlags(providedFlags, flag.Args()))
		must(train.RunWorkerLearnerProbe(os.Stdin, os.Stdout))
		return
	}
	if *mode == "worker-initial-model" {
		must(validateProbeFlags(providedFlags, flag.Args()))
		must(train.RunWorkerInitialModel(os.Stdin, os.Stdout))
		return
	}
	if *mode == "managed-worker" {
		must(validateManagedFlags(providedFlags, flag.Args()))
		must(train.RunManagedWorkerWithLearner(context.Background(), *workerSocket, *workerFD, serveManagedLearner))
		return
	}
	if providedFlags["worker-control-socket"] || providedFlags["worker-session-fd"] {
		must(fmt.Errorf("worker connection flags require -mode managed-worker"))
	}
	effectiveParityThreshold := *parityThreshold
	if providedFlags["parity-loss-threshold"] {
		effectiveParityThreshold = *parityLossThreshold
	}

	if *cpuProfile != "" {
		f, err := os.Create(*cpuProfile)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: create CPU profile: %v\n", err)
			os.Exit(1)
		}
		if err := pprof.StartCPUProfile(f); err != nil {
			_ = f.Close()
			fmt.Fprintf(os.Stderr, "error: start CPU profile: %v\n", err)
			os.Exit(1)
		}
		defer func() {
			pprof.StopCPUProfile()
			_ = f.Close()
		}()
	}
	if *memProfile != "" {
		defer func() {
			f, err := os.Create(*memProfile)
			if err != nil {
				fmt.Fprintf(os.Stderr, "error: create mem profile: %v\n", err)
				return
			}
			runtime.GC()
			_ = pprof.WriteHeapProfile(f)
			_ = f.Close()
		}()
	}

	// Configure backend graph limits before MLX initializes. User-provided
	// environment overrides are preserved.
	train.ConfigureCUDAGraphLimits(*configPath, *configsDir)

	switch *quantize {
	case "none", "int8", "int6":
		// valid
	default:
		fmt.Fprintf(os.Stderr, "error: unsupported -quantize mode %q (supported: none, int8, int6)\n", *quantize)
		os.Exit(1)
	}
	switch *quantMethod {
	case "", "quantile", "sdclip":
		// valid
	default:
		fmt.Fprintf(os.Stderr, "error: unsupported -quant-method %q (supported: quantile, sdclip)\n", *quantMethod)
		os.Exit(1)
	}

	// smoke, prepare, validate, and count modes handle availability themselves
	if *mode == "smoke" {
		must(train.RunSmoke())
		return
	}
	if *mode == "prepare" {
		prepareOutput, err := aliasedStringFlagValue(*prepOutput, "prepare-output-dir", *prepareOutputDir, providedFlags)
		must(err)
		must(train.RunPrepare(train.PrepareOptions{
			ConfigPath:                *configPath,
			Input:                     *prepInput,
			Output:                    prepareOutput,
			InputFormat:               *prepInputFormat,
			VocabSize:                 *prepVocabSize,
			ValSplit:                  *prepValSplit,
			TokenizerPath:             *prepTokenizerPath,
			WWMCompatibleTokenizer:    *prepWWMCompatibleTokenizer,
			TextFieldName:             *prepTextField,
			LabelFieldName:            *prepLabelField,
			LabelFile:                 *prepLabelFile,
			FramePerRecord:            *prepFramePerRecord,
			RecordSeqLen:              *prepRecordSeqLen,
			RecordPADID:               *prepRecordPADID,
			RecordBOSID:               *prepRecordBOSID,
			RecordEOSID:               *prepRecordEOSID,
			RecordOverflow:            *prepRecordOverflow,
			CharVocabSize:             *prepCharVocabSize,
			CharMaxPerToken:           *prepCharMaxPerToken,
			MinimalPairOut:            *prepMinimalPairOut,
			MinimalPairCorruptions:    *prepMinimalPairCorruptions,
			MinimalPairWeights:        *prepMinimalPairWeights,
			MinimalPairMorphology:     *prepMinimalPairMorphology,
			MinimalPairMaxPairs:       *prepMinimalPairMaxPairs,
			MinimalPairSeed:           *prepMinimalPairSeed,
			MinimalPairReportOut:      *prepMinimalPairReportOut,
			MinimalPairSampleOut:      *prepMinimalPairSampleOut,
			MinimalPairSampleCount:    *prepMinimalPairSampleCount,
			NucleotideAlphabet:        *prepNucleotideAlphabet,
			NucleotideAmbiguous:       *prepNucleotideAmbiguous,
			NucleotideInvalidPolicy:   *prepNucleotideInvalidPolicy,
			NucleotideFraming:         *prepNucleotideFraming,
			NucleotideStreamSeparator: *prepNucleotideStreamSeparator,
			ContinuousModality:        *prepContinuousModality,
			CodebookVocabSize:         *prepCodebookVocabSize,
			CodebookModality:          *prepCodebookModality,
			LengthFile:                *prepLengthFile,
		}))
		return
	}
	if *mode == "prepare-pairs" {
		must(train.RunPreparePairsWithOptions(train.PreparePairsOptions{
			ConfigPath: *configPath,
			PairIn:     *pairIn,
			PairOut:    *pairOut,
			VocabSize:  *prepVocabSize,
			MaxLen:     *pairMaxLen,
		}))
		return
	}
	if *mode == "validate" {
		must(train.RunValidate(*configPath))
		return
	}
	if *mode == "count" {
		must(train.RunCount(*configPath))
		return
	}
	if *mode == "optimizer-report" {
		must(train.RunOptimizerReport(*configPath, os.Stdout))
		return
	}
	if *mode == "inspect-contract" {
		if err := train.RunInspectContract(*configPath, *contractProfile, *contractRequire, os.Stdout); err != nil {
			_ = train.WriteContractDiagnostic(os.Stderr, err)
			os.Exit(1)
		}
		return
	}
	if *mode == "export-hf" {
		exportOutput, err := aliasedStringFlagValue(*prepOutput, "export-dir", *exportDir, providedFlags)
		must(err)
		must(train.RunExportHF(train.ExportHFOptions{
			ConfigPath:      *configPath,
			SafetensorsLoad: *safetensorsLoad,
			OutputDir:       exportOutput,
			TokenizerSource: *prepTokenizerPath,
			BOSTokenID:      explicitIntFlag("bos-token-id", *bosTokenID, providedFlags),
			EOSTokenID:      explicitIntFlag("eos-token-id", *eosTokenID, providedFlags),
			PADTokenID:      explicitIntFlag("pad-token-id", *padTokenID, providedFlags),
		}))
		return
	}

	if *mode == "export-torch-state" {
		must(train.RunExportTorchState(train.ExportTorchStateOptions{ConfigPath: *configPath, SafetensorsLoad: *safetensorsLoad, MapPath: *exportMap, OutputDir: *exportDir}))
		return
	}
	if !train.MLXAvailable() {
		fmt.Fprintln(os.Stderr, "error: MLX backend unavailable\n  rebuild with: CGO_ENABLED=1 go build -tags mlx -o mixlab ./cmd/mixlab\n  macOS: requires Apple Silicon and MLX (brew install mlx)\n  Linux: requires CUDA and MLX built from source (see docker/README.md)")
		os.Exit(1)
	}

	opts := train.TrainOptions{
		GeneratedData:     *generated,
		GeneratorLauncher: *launcher,
		SafetensorsPath:   *safetensorsPath,
		SafetensorsLoad:   *safetensorsLoad,
		Resume:            *resume,
		Quantize:          *quantize,
		QuantMethod:       *quantMethod,
		QuantK:            float32(*quantK),
		QuantKEmbed:       float32(*quantKEmbed),
		DoFullEval:        *flagFullEval || *evalAfterTrain,
		LUTDir:            *lutDir,
		CheckpointDir:     *checkpointDir,
		CheckpointEvery:   *checkpointEvery,
		LogEvery:          *logEvery,
		ValEvery:          *valEvery,
		Timing:            *timing,
		PProfAddr:         *pprofAddr,
		TelemetryOut:      *telemetryOut,
	}
	if providedFlags["swa-start"] {
		v := *swaStart
		opts.SWAStartOverride = &v
	}
	if providedFlags["swa-decay"] {
		v := float32(*swaDecay)
		opts.SWADecayOverride = &v
	}
	if providedFlags["swa-interval"] {
		v := *swaInterval
		opts.SWAIntervalOverride = &v
	}

	switch *mode {
	case "predict-grid":
		opts := train.PredictGridOptions{ConfigPath: *configPath, SafetensorsLoad: *safetensorsLoad, Input: *gridIn, Output: *gridOut, Split: *gridSplit}
		if providedFlags["grid-features"] {
			for _, name := range strings.Split(*gridFeatures, ",") {
				opts.Features = append(opts.Features, strings.TrimSpace(name))
			}
		}
		must(train.RunPredictGrid(opts))
	case "arch":
		must(train.RunArch(*configPath, *trainPattern, opts))
	case "arch_race":
		must(train.RunArchRace(*configsDir, *trainPattern, opts))
	case "eval":
		switch {
		case *logprobsOut != "" || *ranksOut != "" || *uncertaintyOut != "" || *logitsOut != "":
			if providedFlags["val-batches"] || *classificationOut != "" {
				must(fmt.Errorf("-val-batches and -classification-out cannot be combined with per-token language-model eval exports"))
			}
			dtype, err := logits.ParseDType(*logitsDType)
			if err != nil {
				must(err)
			}
			form, err := logits.ParseForm(*logitsForm)
			if err != nil {
				must(err)
			}
			must(train.RunEvalExports(*configPath, *trainPattern, *safetensorsLoad, *lutDir, train.EvalExportOptions{
				ValPattern:     *valPattern,
				LogprobsOut:    *logprobsOut,
				RanksOut:       *ranksOut,
				UncertaintyOut: *uncertaintyOut,
				LogitsOut:      *logitsOut,
				LogitsDType:    dtype,
				LogitsForm:     form,
			}))
		default:
			must(train.RunEvalModeWithOptions(*configPath, *trainPattern, *safetensorsLoad, train.EvalModeOptions{
				LUTDir: *lutDir, ValPattern: *valPattern, ValBatches: *valBatches, ClassificationOut: *classificationOut,
			}))
		}
	case "hiddenstats":
		hiddenstatsOutput, err := aliasedStringFlagValue(*prepOutput, "hiddenstats-out", *hiddenstatsOut, providedFlags)
		must(err)
		must(train.RunHiddenstats(*configPath, *trainPattern, *safetensorsLoad, hiddenstatsOutput))
	case "generate":
		eosID := *eosTokenID
		must(train.RunGenerateWithOptions(train.GenerateOptions{
			ConfigPath: *configPath, SafetensorsLoad: *safetensorsLoad, MaxTokens: *maxTokens,
			Temperature: float32(*temperature), TopK: *topK, Prompt: *prompt, SequenceVocabulary: *sequenceVocab,
			NumSamples: *numSamples, GenerationBatch: *genBatch, GenerationSeed: *genSeed, EOSTokenID: &eosID, OutputPath: *generateOut,
			GrammarTablePath: *grammarTable, GrammarPath: *grammarPath, GrammarString: *grammarString,
			GrammarPromptMode: *grammarPromptMode, GrammarOnIncomplete: *grammarOnIncomplete,
			GrammarMaxAttempts: *grammarMaxAttempts, TokenizerPath: *prepTokenizerPath,
		}))
	case "generate-diffusion":
		var confidenceOverride *float64
		if providedFlags["diffusion-confidence-threshold"] {
			v := *diffusionConfidenceThreshold
			confidenceOverride = &v
		}
		must(train.RunGenerateDiffusionWithOptions(train.GenerateDiffusionOptions{
			ConfigPath:                   *configPath,
			SafetensorsLoad:              *safetensorsLoad,
			MaxTokens:                    *maxTokens,
			Prompt:                       *prompt,
			DiffusionStepsPerBlock:       *diffusionStepsPerBlock,
			DiffusionConfidenceThreshold: confidenceOverride,
			DiffusionCommitFloor:         *diffusionCommitFloor,
			DiffusionTemperature:         float32(*diffusionTemperature),
			DiffusionTopK:                *diffusionTopK,
			DiffusionTraceOut:            *diffusionTraceOut,
		}))
	case "score-diffusion":
		must(train.RunScoreDiffusionWithOptions(train.ScoreDiffusionOptions{
			ConfigPath:         *configPath,
			SafetensorsLoad:    *safetensorsLoad,
			ScoreIn:            *scoreIn,
			ScoreOut:           *scoreOut,
			ScoreMode:          *scoreMode,
			ScoreSkipFirst:     *scoreSkipFirst,
			ScorePositionBatch: *scorePositionBatch,
		}))
	case "score-electra":
		must(train.RunScoreElectraWithOptions(train.ScoreElectraOptions{
			ConfigPath:      *configPath,
			SafetensorsLoad: *safetensorsLoad,
			ScoreIn:         *scoreIn,
			ScoreOut:        *scoreOut,
			ScoreSkipFirst:  *scoreSkipFirst,
			ScoreBatch:      *scoreBatch,
		}))
	case "score-ebm":
		must(train.RunScoreEBMWithOptions(train.ScoreEBMOptions{
			ConfigPath:         *configPath,
			SafetensorsLoad:    *safetensorsLoad,
			ScoreIn:            *scoreIn,
			ScoreOut:           *scoreOut,
			ScoreBatch:         *scoreBatch,
			ScorePositionBatch: *scorePositionBatch,
			PLLAggregation:     *scorePLLAggregation,
			PLLWindow:          *scorePLLWindow,
			PLLSkipTokenIDs:    *scorePLLSkipTokenIDs,
			PLLAttributionDump: *scorePLLAttributionDump,
			EmitTokenEnergy:    *scoreEmitTokenEnergy,
			SequenceVocabulary: *sequenceVocab,
		}))
	case "parity":
		must(train.RunParity(train.ParityOptions{
			ConfigPath:      *configPath,
			SafetensorsLoad: *safetensorsLoad,
			HFDir:           *hfDir,
			TokenPattern:    *trainPattern,
			Python:          *parityPython,
			LossThreshold:   effectiveParityThreshold,
			MaxLogitDiff:    *maxLogitDiff,
			LogitTokens:     *parityLogitTokens,
		}))
	default:
		must(fmt.Errorf("unknown mode %q (supported: smoke, validate, arch, arch_race, prepare, prepare-pairs, count, optimizer-report, inspect-contract, eval, hiddenstats, generate, generate-diffusion, score-diffusion, score-electra, score-ebm, predict-grid, export-torch-state, export-hf, parity)", *mode))
	}
}

type flagGroup struct {
	Title string
	Names []string
}

var supportedModes = []string{"smoke", "validate", "arch", "arch_race", "prepare", "prepare-pairs", "count", "optimizer-report", "inspect-contract", "eval", "hiddenstats", "generate", "generate-diffusion", "score-diffusion", "score-electra", "score-ebm", "predict-grid", "export-torch-state", "export-hf", "parity"}

var modeFlagGroups = map[string][]flagGroup{
	"inspect-contract":     {{"Required", []string{"config"}}, {"Contract inspection", []string{"contract-profile", "contract-require"}}},
	"export-torch-state":   {{"Required", []string{"config", "safetensors-load", "export-map", "export-dir"}}},
	"predict-grid":         {{"Required", []string{"config", "safetensors-load", "grid-in", "grid-out"}}, {"Selection", []string{"grid-split", "grid-features"}}},
	"worker-probe":         {{"Internal read-only device probe (no training arguments)", []string{}}},
	"worker-plan":          {{"Internal read-only numerical plan from bounded stdin config", []string{}}},
	"worker-learner-probe": {{"Internal DiLoCo plan and live precision probe from bounded stdin config", []string{}}},
	"worker-initial-model": {{"Internal deterministic DiLoCo initial tensor artifact from bounded stdin config", []string{}}},
	"managed-worker": {
		{"Internal hosting connection (not a standalone training mode)", []string{"worker-control-socket", "worker-session-fd"}},
	},
	"arch": {
		{"Required", []string{"config", "train"}},
		{"Local generated paired grids", []string{"generated-data", "generator-launcher"}},
		{"Checkpointing", []string{"safetensors", "safetensors-load", "resume", "checkpoint-dir", "checkpoint-every"}},
		{"Training run controls", []string{"eval", "eval-after-train", "lut-dir", "log-every", "val-every", "timing", "swa-start", "swa-decay", "swa-interval"}},
		{"Quantization", []string{"quantize", "quant-method", "quant-k", "quant-k-embed"}},
		{"Profiling and telemetry", []string{"cpuprofile", "memprofile", "pprof-addr", "telemetry-out"}},
	},
	"arch_race": {
		{"Required", []string{"configs", "train"}},
		{"Checkpointing and eval", []string{"safetensors", "safetensors-load", "eval", "eval-after-train", "lut-dir"}},
		{"Run controls", []string{"log-every", "val-every", "timing"}},
		{"Quantization", []string{"quantize", "quant-method", "quant-k", "quant-k-embed"}},
		{"Profiling and telemetry", []string{"cpuprofile", "memprofile", "pprof-addr", "telemetry-out"}},
	},
	"prepare": {
		{"Required", []string{"input"}},
		{"Output", []string{"prepare-output-dir", "output"}},
		{"Input and split", []string{"input-format", "val-split"}},
		{"Text tokenizer/data", []string{"vocab-size", "tokenizer-path", "wwm-compatible-tokenizer", "text-field"}},
		{"Sequence classification labels", []string{"label-field", "label-file"}},
		{"Continuous feature arrays", []string{"continuous-modality", "config"}},
		{"Discrete codebook arrays", []string{"codebook-vocab-size", "codebook-modality", "length-file"}},
		{"Per-record framing", []string{"frame-per-record", "record-seq-len", "record-pad-id", "record-bos-id", "record-eos-id", "record-overflow"}},
		{"FASTA nucleotide data", []string{"nucleotide-alphabet", "nucleotide-ambiguous-symbols", "nucleotide-invalid-symbol-policy", "nucleotide-framing", "nucleotide-stream-separator"}},
		{"Character feature artifact", []string{"char-vocab-size", "char-max-per-token"}},
		{"Minimal pair artifact", []string{"minimal-pair-out", "minimal-pair-corruptions", "minimal-pair-weights", "minimal-pair-morphology", "minimal-pair-max-pairs", "minimal-pair-seed", "minimal-pair-report-out", "minimal-pair-sample-out", "minimal-pair-sample-count"}},
	},
	"prepare-pairs": {
		{"Input", []string{"pair-in", "config"}},
		{"Validation", []string{"vocab-size", "pair-max-len"}},
		{"Output", []string{"pair-out"}},
	},
	"validate": {
		{"Required", []string{"config"}},
	},
	"count": {
		{"Required", []string{"config"}},
	},
	"optimizer-report": {
		{"Required", []string{"config"}},
	},
	"eval": {
		{"Required", []string{"config", "safetensors-load"}},
		{"Evaluation data", []string{"val", "train"}},
		{"Lookup tables", []string{"lut-dir"}},
		{"Classification evaluation", []string{"val-batches", "classification-out"}},
		{"Per-token exports", []string{"logprobs-out", "ranks-out", "uncertainty-out", "logits-out", "logits-dtype", "logits-form"}},
	},
	"hiddenstats": {
		{"Required", []string{"config", "train", "safetensors-load"}},
		{"Output", []string{"hiddenstats-out", "output"}},
	},
	"generate": {
		{"Required", []string{"config", "safetensors-load", "prompt"}},
		{"Sampling", []string{"max-tokens", "temperature", "top-k", "num-samples", "gen-batch", "gen-seed", "eos-token-id"}},
		{"Output", []string{"generate-out"}},
		{"Sequence strings", []string{"sequence-vocab"}},
		{"Constraints", []string{"grammar-table", "grammar", "grammar-string", "grammar-prompt-mode", "grammar-on-incomplete", "grammar-max-attempts", "tokenizer-path"}},
	},
	"generate-diffusion": {
		{"Required", []string{"config", "safetensors-load", "prompt"}},
		{"Sampling", []string{"max-tokens", "diffusion-steps-per-block", "diffusion-confidence-threshold", "diffusion-commit-floor", "diffusion-temperature", "diffusion-top-k", "diffusion-trace-out"}},
	},
	"score-diffusion": {
		{"Required", []string{"config", "safetensors-load", "score-in", "score-out"}},
		{"Scoring", []string{"score-mode", "score-skip-first", "score-position-batch"}},
	},
	"score-electra": {
		{"Required", []string{"config", "safetensors-load", "score-in", "score-out"}},
		{"Scoring", []string{"score-skip-first", "score-batch"}},
	},
	"score-ebm": {
		{"Required", []string{"config", "safetensors-load", "score-in", "score-out"}},
		{"Scoring", []string{"score-batch", "score-position-batch", "score-pll-aggregation", "score-pll-window", "score-pll-attribution-dump", "score-pll-skip-token-ids", "score-emit-token-energy"}},
		{"Sequence strings", []string{"sequence-vocab"}},
	},
	"export-hf": {
		{"Required", []string{"config", "safetensors-load"}},
		{"Output", []string{"export-dir", "output"}},
		{"Tokenizer", []string{"tokenizer-path"}},
		{"Special tokens", []string{"bos-token-id", "eos-token-id", "pad-token-id"}},
	},
	"parity": {
		{"Required", []string{"config", "safetensors-load", "hf", "train"}},
		{"Thresholds", []string{"threshold", "parity-loss-threshold", "max-logit-diff", "parity-logit-tokens"}},
		{"Python", []string{"parity-python"}},
	},
	"smoke": {
		{"Options", []string{}},
	},
}

func requestedHelpMode(args []string) string {
	for i := 0; i < len(args); i++ {
		arg := args[i]
		switch {
		case arg == "-mode" || arg == "--mode":
			if i+1 < len(args) {
				return args[i+1]
			}
		case strings.HasPrefix(arg, "-mode="):
			return strings.TrimPrefix(arg, "-mode=")
		case strings.HasPrefix(arg, "--mode="):
			return strings.TrimPrefix(arg, "--mode=")
		}
	}
	return ""
}

// fprintf/fprintln write usage text to an arbitrary io.Writer (os.Stderr in
// production, a buffer in tests). Usage output has nowhere useful to report a
// write error, so the result is intentionally discarded.
func fprintf(w io.Writer, format string, a ...any) { _, _ = fmt.Fprintf(w, format, a...) }
func fprintln(w io.Writer, a ...any)               { _, _ = fmt.Fprintln(w, a...) }

func printUsage(w io.Writer, mode string) {
	if mode == "" {
		fprintf(w, "Usage: mixlab -mode MODE [flags]\n\n")
		fprintf(w, "Modes: %s\n\n", strings.Join(supportedModes, ", "))
		fprintln(w, "Use `mixlab -mode MODE -h` for mode-specific flags.")
		fprintln(w, "Common flags:")
		printFlagGroup(w, flagGroup{"", []string{"mode", "config", "train", "safetensors", "safetensors-load", "version"}})
		return
	}
	groups, ok := modeFlagGroups[mode]
	if !ok {
		fprintf(w, "Unknown mode %q.\n\n", mode)
		printUsage(w, "")
		return
	}
	fprintf(w, "Usage: mixlab -mode %s [flags]\n\n", mode)
	for _, group := range groups {
		printFlagGroup(w, group)
	}
	if mode == "prepare" || mode == "export-hf" || mode == "hiddenstats" {
		fprintln(w, "\n`-output` remains supported. Prefer the mode-specific alias in new scripts when available.")
	}
}

func printFlagGroup(w io.Writer, group flagGroup) {
	if group.Title != "" {
		fprintf(w, "%s:\n", group.Title)
	}
	if len(group.Names) == 0 {
		fprintln(w, "  (no flags)")
		return
	}
	for _, name := range group.Names {
		f := flag.Lookup(name)
		if f == nil {
			continue
		}
		valueName, usage := flag.UnquoteUsage(f)
		if valueName != "" {
			fprintf(w, "  -%s %s\n", f.Name, valueName)
		} else {
			fprintf(w, "  -%s\n", f.Name)
		}
		fprintf(w, "      %s", usage)
		if f.DefValue != "" && f.DefValue != "false" {
			fprintf(w, " (default %s)", f.DefValue)
		}
		fprintln(w)
	}
}

// aliasedStringFlagValue resolves the legacy -output flag against a
// mode-specific alias (e.g. -export-dir). The alias wins when set; providing
// both with conflicting non-empty values is an error.
func aliasedStringFlagValue(outputValue, aliasName, aliasValue string, provided map[string]bool) (string, error) {
	if !provided[aliasName] {
		return outputValue, nil
	}
	if provided["output"] && outputValue != "" && aliasValue != "" && outputValue != aliasValue {
		return "", fmt.Errorf("-output and -%s both provided with different values", aliasName)
	}
	return aliasValue, nil
}

func providedFlagSet() map[string]bool {
	provided := make(map[string]bool)
	flag.Visit(func(f *flag.Flag) {
		provided[f.Name] = true
	})
	return provided
}

func explicitIntFlag(name string, value int, provided map[string]bool) *int {
	if !provided[name] {
		return nil
	}
	out := value
	return &out
}

func must(err error) {
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
}
