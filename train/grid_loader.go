package train

import (
	"context"
	"fmt"
	"time"

	"github.com/mrothroc/mixlab/data"
	"github.com/mrothroc/mixlab/internal/gridgen"
)

type gridStream interface {
	Next() (data.GridBatch, int, error)
	Close() error
}

type gridSource struct {
	Geometry  data.GridGeometry
	prepared  *data.GridDataset
	generated *gridgen.Source
	seed      int64
}

func (opts TrainOptions) generated() bool {
	return opts.GeneratedData != "" || opts.GeneratorLauncher != ""
}

func openGridSource(cfg *ArchConfig, manifest string, opts TrainOptions, val *data.GridDataset) (*gridSource, error) {
	if !opts.generated() {
		d, err := data.OpenGridDataset(manifest, "train")
		if err != nil {
			return nil, err
		}
		if err := checkGridGeometry(cfg, d.Geometry, true); err != nil {
			_ = d.Close()
			return nil, err
		}
		return &gridSource{Geometry: d.Geometry, prepared: d, seed: cfg.Training.Seed}, nil
	}
	if opts.managed != nil || cfg.Training.Distributed != nil || cfg.InputAdapter.PairedGrid == nil || cfg.Training.GridAugmentation != nil {
		return nil, fmt.Errorf("generated data requires local paired-grid training without grid_augmentation")
	}
	if loader := cfg.Training.GridLoader; loader != nil && loader.ReadWorkers != 0 {
		return nil, fmt.Errorf("read_workers applies to prepared data; configure generated workers in the launcher")
	}
	if val == nil {
		return nil, fmt.Errorf("generated data requires a fixed prepared val split in -train")
	}
	g, err := modelGridGeometry(cfg)
	if err != nil {
		return nil, err
	}
	hash, err := val.ContentDigest()
	if err != nil {
		return nil, fmt.Errorf("hash fixed validation: %w", err)
	}
	s, err := gridgen.Open(opts.GeneratedData, opts.GeneratorLauncher, g, hash)
	if err != nil {
		return nil, err
	}
	return &gridSource{Geometry: g, generated: s, seed: s.Seed}, nil
}

func (d *gridSource) identity() gridgen.Identity {
	if d.generated != nil {
		return d.generated.Identity
	}
	return nil
}

func (d *gridSource) Len() int {
	if d.generated != nil {
		return d.generated.Count
	}
	return d.prepared.Len()
}

func (d *gridSource) Close() error {
	if d.prepared != nil {
		return d.prepared.Close()
	}
	return nil
}

func (ds *gridSource) replay(cfg *ArchConfig, consumed *data.GridSampler, startStep int) (*data.GridSampler, error) {
	producer, err := data.NewGridSampler(ds.Len(), ds.seed)
	if err != nil {
		return nil, err
	}
	if startStep > 0 {
		if err = producer.Restore(consumed.Snapshot(), startStep, cfg.Training.BatchSize); err != nil {
			return nil, err
		}
	}
	return producer, nil
}

func (ds *gridSource) stream(ctx context.Context, cfg *ArchConfig, consumed *data.GridSampler, startStep, steps int) (gridStream, error) {
	producer, err := ds.replay(cfg, consumed, startStep)
	if err != nil {
		return nil, err
	}
	s := cfg.Training.GridLoader
	if ds.generated != nil {
		p, err := ds.generated.Start(ctx, producer, cfg.Training.BatchSize, s.EffectivePrefetchBatches(), steps-startStep)
		if err != nil {
			return nil, err
		}
		stats := p.Stats()
		fmt.Printf("  [%s] generated grid loader: workers=%d slots=%d decoded_pool=%.2fMiB wire_scratch=%.2fMiB startup=%s\n", cfg.Name, stats.Workers, stats.Slots, float64(stats.DecodedBytes)/(1<<20), float64(stats.ScratchBytes)/(1<<20), stats.Startup.Round(time.Millisecond))
		return p, nil
	}
	opts := data.GridPrefetchOptions{BatchSize: cfg.Training.BatchSize, Depth: s.EffectivePrefetchBatches(),
		VectorPoints: cfg.InputAdapter.VectorPoints,
		Workers:      s.EffectiveReadWorkers(cfg.Training.BatchSize), Steps: max(0, steps-startStep), Seed: cfg.Training.Seed,
		Dihedral: cfg.Training.GridAugmentation != nil && cfg.Training.GridAugmentation.Dihedral}
	p, err := data.NewGridPrefetch(ds.prepared, producer, opts)
	if err != nil {
		return nil, err
	}
	decoded, scratch := data.GridLoaderMemoryBounds(ds.Geometry, ds.prepared.DType, opts)
	fmt.Printf("  [%s] grid loader: prefetch_batches=%d read_workers=%d decoded_pool=%.1fMiB scratch_bound=%.1fMiB (excludes index metadata and page cache)\n", cfg.Name, opts.Depth, opts.Workers, float64(decoded)/(1<<20), float64(scratch)/(1<<20))
	return p, nil
}

// Paired preflight reads the real next batch on a speculative cursor.
// Unpaired preflight retains its original unaugmented first-record probe.
func (ds *gridSource) probe(ctx context.Context, cfg *ArchConfig, consumed *data.GridSampler, step int) (data.GridBatch, int, error) {
	if ds.generated != nil {
		p, err := ds.stream(ctx, cfg, consumed, step, step+1)
		if err != nil {
			return data.GridBatch{}, 0, err
		}
		b, epoch, err := p.Next()
		if closeErr := p.Close(); err == nil {
			err = closeErr
		}
		return b, epoch, err
	}
	bs := cfg.Training.BatchSize
	ids := make([]int, min(bs, ds.Len()))
	epoch := 0
	if ds.Geometry.Paired() {
		p, err := ds.replay(cfg, consumed, step)
		if err != nil {
			return data.GridBatch{}, 0, err
		}
		ids, epoch, _, err = p.Next(bs)
		if err != nil {
			return data.GridBatch{}, 0, err
		}
	} else {
		for i := range ids {
			ids[i] = i
		}
	}
	b, err := data.NewGridBatch(ds.Geometry, bs)
	if err != nil {
		return b, 0, err
	}
	reader, err := data.NewGridBatchReader(ds.prepared, cfg.Training.GridLoader.EffectiveReadWorkers(bs))
	if err != nil {
		return b, 0, err
	}
	err = reader.ReadInto(ids, &b)
	if closeErr := reader.Close(); err == nil {
		err = closeErr
	}
	return b, epoch, err
}

type gridThroughput struct {
	compute, active, wait time.Duration
	records, allRecords   int
}

func (t *gridThroughput) observe(count int, wait, compute, active time.Duration, warmup bool) {
	t.allRecords += count
	if warmup {
		return
	}
	t.records += count
	t.compute += compute
	t.active += active
	t.wait += wait
}

func (t gridThroughput) rates(elapsed time.Duration) (compute, training, wall, waitPercent float64) {
	if t.compute > 0 {
		compute = float64(t.records) / t.compute.Seconds()
	}
	if t.active > 0 {
		training = float64(t.records) / t.active.Seconds()
		waitPercent = 100 * t.wait.Seconds() / t.active.Seconds()
	}
	if elapsed > 0 {
		wall = float64(t.allRecords) / elapsed.Seconds()
	}
	return
}
