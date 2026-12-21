package gridgen

import (
	"context"
	"errors"
	"fmt"
	"io"
	"runtime"
	"sync"
	"time"

	"github.com/mrothroc/mixlab/data"
)

type Stats struct {
	Workers, Slots, ReorderPeak, DecodedBytes, ScratchBytes int
	Startup                                                 time.Duration
	MaxWorkerRSS                                            int64
}

// Stream has a single consumer. Next releases the last returned batch;
// Close joins all owned processes. The caller can cancel via context.
type Stream struct {
	ctx                 context.Context
	cancel              context.CancelCauseFunc
	sampler             *data.GridSampler
	seed                int64
	total, issued, head int
	jobs, done          chan delivery
	pending             map[int]delivery
	current             delivery
	workers             []*worker
	wg                  sync.WaitGroup
	stats               Stats
	closed              bool
}

func (s *Source) Start(ctx context.Context, sampler *data.GridSampler, batch, depth, steps int) (*Stream, error) {
	start := time.Now()
	if sampler == nil || batch < 1 || batch > 2048 || steps < 1 || depth < 0 || depth > 64 {
		return nil, fmt.Errorf("invalid generated stream sizes (batch must be in [1,2048], depth in [0,64])")
	}
	slots := min(steps, depth+1)
	c, cancel := context.WithCancelCause(ctx)
	p := &Stream{ctx: c, cancel: cancel, sampler: sampler, seed: s.Seed, total: steps,
		jobs: make(chan delivery, slots), done: make(chan delivery, slots), pending: make(map[int]delivery)}
	for i := 0; i < slots; i++ {
		b, err := data.NewGridBatch(s.geometry, batch)
		if err != nil {
			cancel(err)
			return nil, err
		}
		for _, plane := range planes(&b) {
			p.stats.DecodedBytes += 4 * len(plane)
		}
		if err = p.issue(&b); err != nil {
			cancel(err)
			return nil, err
		}
	}
	fail := func(e error) (*Stream, error) {
		cancel(e)
		_ = p.Close()
		return nil, e
	}
	for i := 0; i < min(s.launch.Workers, slots); i++ {
		if err := context.Cause(ctx); err != nil {
			return fail(err)
		}
		w, err := launch(s.launch.Argv)
		if err != nil {
			return fail(fmt.Errorf("start generator: %w", err))
		}
		p.workers = append(p.workers, w)
	}
	for i, w := range p.workers {
		if err := w.bounded(c, s.timeout, func() error { return w.handshake(s, batch) }); err != nil {
			return fail(fmt.Errorf("generator %d handshake: %w", i, err))
		}
	}
	p.stats.Startup = time.Since(start)
	p.stats.Workers = len(p.workers)
	p.stats.Slots = slots
	p.stats.ScratchBytes = scratchBytes * len(p.workers)
	for _, w := range p.workers {
		p.wg.Go(func() { p.serve(w, s.timeout) })
	}
	return p, nil
}

// A job can be issued only with a reserved batch. Queued, active, completed,
// reordered and consumer-owned batches all share the same slot budget.
func (p *Stream) issue(b *data.GridBatch) error {
	if p.issued >= p.total {
		return nil
	}
	slots, epoch, _, err := p.sampler.Next(b.BatchSize)
	if err != nil {
		return err
	}
	q := request{Seq: p.issued, Epoch: epoch, Slots: slots, Seeds: make([]string, len(slots))}
	for j, id := range slots {
		q.Seeds[j] = Seed(p.seed, epoch, id)
	}
	p.jobs <- delivery{req: q, batch: b}
	p.issued++
	return nil
}

func (p *Stream) serve(w *worker, timeout time.Duration) {
	for {
		select {
		case <-p.ctx.Done():
			return
		case d := <-p.jobs:
			if p.ctx.Err() != nil {
				return
			}
			if err := w.bounded(p.ctx, timeout, func() error { return w.exchange(&d) }); err != nil {
				p.cancel(fmt.Errorf("generator request=%d epoch=%d slots=%v: %w", d.req.Seq, d.req.Epoch, d.req.Slots, err))
				return
			}
			p.done <- d
		}
	}
}

func (p *Stream) Next() (data.GridBatch, int, error) {
	if p.closed || p.head == p.total {
		return data.GridBatch{}, 0, io.EOF
	}
	if p.current.batch != nil {
		if err := p.issue(p.current.batch); err != nil {
			return data.GridBatch{}, 0, err
		}
		p.current = delivery{}
	}
	for {
		if err := context.Cause(p.ctx); err != nil {
			return data.GridBatch{}, 0, err
		}
		if d, ok := p.pending[p.head]; ok {
			delete(p.pending, p.head)
			p.current = d
			p.head++
			return *d.batch, d.req.Epoch, nil
		}
		select {
		case <-p.ctx.Done():
			return data.GridBatch{}, 0, context.Cause(p.ctx)
		case d := <-p.done:
			p.pending[d.req.Seq] = d
			if d.req.Seq != p.head {
				p.stats.ReorderPeak = max(p.stats.ReorderPeak, len(p.pending))
			}
		}
	}
}

func (p *Stream) Sources() []string { return p.current.sources }
func (p *Stream) Stats() Stats      { return p.stats }

func (p *Stream) Close() error {
	if p.closed {
		return nil
	}
	p.closed = true
	err := context.Cause(p.ctx)
	p.cancel(nil)
	p.wg.Wait()
	abort := err != nil || p.head < p.total
	var mu sync.Mutex
	for _, w := range p.workers {
		p.wg.Go(func() {
			e := w.close(abort)
			rss := peakRSS(w.cmd)
			if runtime.GOOS == "linux" {
				rss *= 1024
			}
			mu.Lock()
			defer mu.Unlock()
			p.stats.MaxWorkerRSS = max(p.stats.MaxWorkerRSS, rss)
			if e != nil {
				err = errors.Join(err, fmt.Errorf("generator shutdown: %w", e))
			}
		})
	}
	p.wg.Wait()
	p.current = delivery{}
	p.pending, p.jobs, p.done = nil, nil, nil
	return err
}
