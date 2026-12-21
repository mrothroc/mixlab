package gridgen

import (
	"context"
	"fmt"
	"io"
	"os/exec"
	"sync"
	"time"
)

const scratchBytes = 64 << 10

// Never block a worker on diagnostics, including on a protocol fault.
type diagnostics struct {
	mu  sync.Mutex
	buf []byte
}

func (d *diagnostics) Write(p []byte) (int, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.buf = append(d.buf, p[:min(len(p), 4096-len(d.buf))]...)
	return len(p), nil
}

func (d *diagnostics) annotate(err error) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if len(d.buf) == 0 {
		return err
	}
	return fmt.Errorf("%w (generator stderr: %q)", err, d.buf)
}

type worker struct {
	cmd     *exec.Cmd
	in      io.WriteCloser
	out     io.ReadCloser
	stderr  diagnostics
	scratch [scratchBytes]byte
}

func launch(argv []string) (*worker, error) {
	cmd := exec.Command(argv[0], argv[1:]...)
	if err := isolate(cmd); err != nil {
		return nil, err
	}
	cmd.Env = []string{"PATH=/usr/bin:/bin", "OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=1", "VECLIB_MAXIMUM_THREADS=1"}
	cmd.WaitDelay = time.Second
	w := &worker{cmd: cmd}
	cmd.Stderr = &w.stderr
	var err error
	w.in, err = cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	w.out, err = cmd.StdoutPipe()
	if err != nil {
		_ = w.in.Close()
		return nil, err
	}
	if err = cmd.Start(); err != nil {
		return nil, err
	}
	return w, nil
}

// One owner performs all reads/writes. Interrupt both pipes on deadline,
// including if a descendant inherited the other end of a pipe.
func (w *worker) bounded(ctx context.Context, deadline time.Duration, fn func() error) error {
	op, cancel := context.WithTimeout(ctx, deadline)
	defer cancel()
	stopped := make(chan struct{})
	stop := context.AfterFunc(op, func() {
		terminate(w.cmd)
		_ = w.in.Close()
		_ = w.out.Close()
		close(stopped)
	})
	err := fn()
	if !stop() {
		<-stopped
	}
	if ctx.Err() != nil {
		return context.Cause(ctx)
	}
	if op.Err() != nil {
		return fmt.Errorf("generator timeout after %s", deadline)
	}
	if err != nil {
		return w.stderr.annotate(err)
	}
	return nil
}

func (w *worker) close(abort bool) error {
	_ = w.in.Close()
	if abort {
		terminate(w.cmd)
		_ = w.cmd.Wait()
		return nil
	}
	// EOF is the shutdown message. Reject extra frames even after the last draw.
	err := w.bounded(context.Background(), 2*time.Second, func() error {
		var extra [1]byte
		_, e := io.ReadFull(w.out, extra[:])
		if e == io.EOF {
			return nil
		}
		return fmt.Errorf("unexpected generator output at shutdown")
	})
	if err != nil {
		terminate(w.cmd)
	}
	timer := time.AfterFunc(2*time.Second, func() { terminate(w.cmd) })
	waitErr := w.cmd.Wait()
	timer.Stop()
	if err != nil {
		return err
	}
	if waitErr != nil {
		return w.stderr.annotate(waitErr)
	}
	return nil
}
