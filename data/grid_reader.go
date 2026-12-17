package data

import (
	"fmt"
	"sort"
	"sync"
)

// NewGridBatch allocates caller-owned decoded storage, including padded rows.
func NewGridBatch(g GridGeometry, batchSize int) (GridBatch, error) {
	if err := g.Validate(); err != nil {
		return GridBatch{}, err
	}
	p := g.payload()
	if batchSize <= 0 || int64(batchSize) > mathMaxGridBatchElements/p.elements() {
		return GridBatch{}, fmt.Errorf("grid batch exceeds element limit or invalid batch size")
	}
	alloc := func(n int) []float32 { return make([]float32, batchSize*n) }
	return GridBatch{BatchSize: batchSize, Geometry: g, IDs: make([]string, batchSize),
		Inputs: alloc(p.x), PairedInputs: alloc(p.z), Targets: alloc(p.y), LossMask: alloc(p.mask), LossWeights: alloc(p.weights), Vectors: alloc(p.v)}, nil
}

func (b *GridBatch) validStorage() bool {
	p, n := b.Geometry.payload(), b.BatchSize
	return int64(n) <= mathMaxGridBatchElements/p.elements() &&
		len(b.Inputs) == n*p.x && len(b.PairedInputs) == n*p.z && len(b.Targets) == n*p.y &&
		len(b.LossMask) == n*p.mask && len(b.LossWeights) == n*p.weights && len(b.Vectors) == n*p.v && len(b.IDs) == n
}

func (s *GridShard) readRow(index, row int, b *GridBatch) error {
	p := b.Geometry.payload()
	at := func(v []float32, n int) []float32 { return v[row*n : (row+1)*n] }
	return s.readRecord(index, at(b.Inputs, p.x), at(b.PairedInputs, p.z), at(b.Targets, p.y), at(b.LossMask, p.mask), at(b.LossWeights, p.weights), at(b.Vectors, p.v))
}

type gridReadWorker struct {
	shard *GridShard
	index int
}

// GridBatchReader owns at most Workers shard handles and encoded-record scratch
// buffers. ReadInto and Close must not overlap; the dataset index is read-only.
// Unlike GridDataset.ReadBatch, decoded storage belongs to the caller.
type GridBatchReader struct {
	dataset *GridDataset
	workers []gridReadWorker
}

func NewGridBatchReader(d *GridDataset, workers int) (*GridBatchReader, error) {
	if d == nil || workers <= 0 {
		return nil, fmt.Errorf("invalid grid read worker count")
	}
	return &GridBatchReader{dataset: d, workers: make([]gridReadWorker, workers)}, nil
}

func (r *GridBatchReader) Close() error {
	var first error
	for i := range r.workers {
		w := &r.workers[i]
		if w.shard != nil {
			if err := w.shard.Close(); first == nil {
				first = err
			}
			w.shard = nil
		}
	}
	return first
}

func (r *GridBatchReader) ReadInto(indices []int, b *GridBatch) error {
	d := r.dataset
	if b == nil || b.Geometry != d.Geometry || b.BatchSize <= 0 || len(indices) == 0 || len(indices) > b.BatchSize {
		return fmt.Errorf("invalid grid batch")
	}
	if !b.validStorage() {
		return fmt.Errorf("invalid grid batch buffers")
	}
	rows := make([]int, len(indices))
	for row, index := range indices {
		if index < 0 || index >= d.Len() {
			return fmt.Errorf("grid index out of range")
		}
		rows[row] = row
	}
	// Group disk accesses by shard without changing their destination row order.
	sort.SliceStable(rows, func(i, j int) bool { return d.records[indices[rows[i]]].shard < d.records[indices[rows[j]]].shard })
	clear(b.Inputs)
	clear(b.PairedInputs)
	clear(b.LossWeights)
	clear(b.Targets)
	clear(b.LossMask)
	clear(b.IDs)
	clear(b.Vectors)
	b.Count = len(indices)
	errs := make([]error, len(indices))
	n := min(len(r.workers), len(indices))
	read := func(worker, start, end int) {
		w := &r.workers[worker]
		for _, row := range rows[start:end] {
			ref := d.records[indices[row]]
			if w.shard == nil || w.index != ref.shard {
				if w.shard != nil {
					errs[row] = w.shard.Close()
					w.shard = nil
				}
				if errs[row] == nil {
					w.shard, errs[row] = OpenGridShard(d.paths[ref.shard])
				}
				w.index = ref.shard
			}
			if errs[row] == nil {
				errs[row] = d.checkShard(w.shard)
			}
			if errs[row] == nil {
				errs[row] = w.shard.readRow(ref.index, row, b)
			}
			if errs[row] != nil {
				errs[row] = fmt.Errorf("grid record %q: %w", ref.id, errs[row])
			}
			b.IDs[row] = ref.id
		}
	}
	if n == 1 {
		read(0, 0, len(rows))
	} else {
		var wg sync.WaitGroup
		for i := 0; i < n; i++ {
			wg.Add(1)
			go func(worker int) { defer wg.Done(); read(worker, worker*len(rows)/n, (worker+1)*len(rows)/n) }(i)
		}
		wg.Wait()
	}
	// Report the first input-order error, independent of worker scheduling.
	for _, err := range errs {
		if err != nil {
			return err
		}
	}
	padGridVectors(b)
	return nil
}
