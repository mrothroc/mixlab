//go:build unix

package gridgen

import (
	"os"
	"syscall"
	"testing"
	"time"
)

func TestSourceRejectsFIFOWithoutBlocking(t *testing.T) {
	src, launcher, path := inputs(t, "worker")
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if err := syscall.Mkfifo(path, 0600); err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() { _, err := Open(src, launcher, tiny, "val"); done <- err }()
	select {
	case err := <-done:
		if err == nil {
			t.Fatal("accepted FIFO")
		}
	case <-time.After(time.Second):
		// Unblock an implementation that erroneously tried to read first.
		if fd, err := syscall.Open(path, syscall.O_WRONLY|syscall.O_NONBLOCK, 0); err == nil {
			_ = syscall.Close(fd)
		}
		t.Fatal("blocked opening FIFO")
	}
}
