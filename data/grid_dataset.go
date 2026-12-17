package data

import (
	"fmt"
	"path/filepath"
	"sort"
)

type gridRecordRef struct {
	shard, index int
	id           string
}

// GridDataset stores a small record index and at most one open shard/scratch.
type GridDataset struct {
	Geometry GridGeometry
	DType    string
	format   string
	paths    []string
	records  []gridRecordRef
	reader   *GridBatchReader
	batch    GridBatch
}

type GridBatch struct {
	Vectors, PairedInputs, LossWeights []float32
	Inputs, Targets, LossMask          []float32
	IDs                                []string
	Count, BatchSize                   int
	Geometry                           GridGeometry
}

func OpenGridDataset(manifestPath, split string) (*GridDataset, error) {
	m, err := LoadDatasetManifest(manifestPath)
	if err != nil {
		return nil, err
	}
	if m.Representation != "grid" || m.Grid == nil {
		return nil, fmt.Errorf("expected grid dataset manifest")
	}
	s, ok := m.Splits[split]
	if !ok {
		return nil, fmt.Errorf("grid split %q not found", split)
	}
	paths, err := filepath.Glob(filepath.Join(filepath.Dir(manifestPath), s.Pattern))
	if err != nil {
		return nil, err
	}
	sort.Strings(paths)
	if len(paths) != s.Shards {
		return nil, fmt.Errorf("grid split shard count mismatch")
	}
	d := &GridDataset{Geometry: *m.Grid, DType: m.FeatureDType, format: m.ShardFormat, paths: paths}
	seen := map[string]bool{}
	for n, path := range paths {
		shard, err := OpenGridShard(path)
		if err != nil {
			return nil, fmt.Errorf("grid shard %s: %w", path, err)
		}
		if err := d.checkShard(shard); err != nil {
			_ = shard.Close()
			return nil, err
		}
		for j, id := range shard.IDs {
			if seen[id] {
				_ = shard.Close()
				return nil, fmt.Errorf("duplicate grid ID %q across shards", id)
			}
			seen[id] = true
			d.records = append(d.records, gridRecordRef{n, j, id})
		}
		if err = shard.Close(); err != nil {
			return nil, err
		}
	}
	if int64(len(d.records)) != s.Sequences {
		return nil, fmt.Errorf("grid record count mismatch")
	}
	return d, nil
}

func (d *GridDataset) Len() int { return len(d.records) }
func (d *GridDataset) Close() error {
	if d.reader == nil {
		return nil
	}
	err := d.reader.Close()
	d.reader = nil
	return err
}

// ReadBatch reuses batch storage; callers must finish consuming it before the
// next call. Short batches have zero maps/loss masks and duplicate a real vector.
func (d *GridDataset) ReadBatch(indices []int, batchSize int) (GridBatch, error) {
	if batchSize <= 0 || len(indices) > batchSize || len(indices) == 0 {
		return GridBatch{}, fmt.Errorf("invalid grid batch size")
	}
	if d.batch.BatchSize != batchSize {
		b, err := NewGridBatch(d.Geometry, batchSize)
		if err != nil {
			return GridBatch{}, err
		}
		d.batch = b
	}
	if d.reader == nil {
		r, err := NewGridBatchReader(d, 1)
		if err != nil {
			return GridBatch{}, err
		}
		d.reader = r
	}
	if err := d.reader.ReadInto(indices, &d.batch); err != nil {
		return GridBatch{}, err
	}
	return d.batch, nil
}

// Includes input, target and broadcast mask buffers (at most 1 GiB total).
const mathMaxGridBatchElements = 1 << 28
