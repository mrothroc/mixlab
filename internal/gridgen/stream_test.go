package gridgen

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/mrothroc/mixlab/data"
)

// Independent wire fixture. No optional Python modules or user environment.
const fixture = `
import json, sys, time, struct, hashlib
from pathlib import Path
r,w=sys.stdin.buffer,sys.stdout.buffer
def recv():
    n=r.read(4)
    return json.loads(r.read(int.from_bytes(n,'little'))) if n else None
def send(h):
    b=json.dumps(h).encode()
    w.write(struct.pack('<I',len(b))+b)
    w.flush()
h=recv()
if fault=='handshake': time.sleep(30)
send(dict(version=1, dtype="f32le", layout="NHWC", shapes=h["shapes"],
          generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          environment={"fixture":"2" if fault=='runtime' else "1"}))
while q:=recv():
    f=fault if not q["request"] else ""
    if f=='delay': time.sleep(0.4)
    if f=='stall': time.sleep(30)
    if f=='exit':
        print("bad source",file=sys.stderr,flush=True)
        sys.exit(3)
    if f=='stderr':
        sys.stderr.write("x"*500000)
        sys.stderr.flush()
    if f=='size':
        w.write(b'\xff'*4)
        w.flush()
        continue
    n=len(q["slots"])
    a=[]
    for i,size in enumerate([12,4,6,6]):
        values=[float(int(s)%1234567) if i<2 else 1.0 for s in q["seeds"] for _ in range(size)]
        if f=='nan' and not i:values[0]=float("nan")
        if f=='target' and i==2:values[0]=2.0
        if f=='negative' and i==3:values[0]=-1
        a.append(struct.pack('<%df'%len(values),*values))
    hdr=dict(request=q["request"], epoch=q["epoch"], slots=q["slots"], sources=[str(i) for i in q["slots"]], lengths=list(map(len,a)))
    if f=="id": hdr["request"]+=1
    if f=="order": hdr["slots"].reverse()
    if f=="source": hdr["sources"][0]=""
    if f=="length": hdr["lengths"][1]+=4
    send(hdr)
    if f=="body": time.sleep(30)
    if f=="short":sys.exit(4)
    w.write(b"".join(a))
    w.flush()
    if f=="duplicate": send(hdr)
`

func generated(t *testing.T, fault string, workers int) *Source {
	t.Helper()
	py, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 missing")
	}
	src, launch, _ := inputs(t, fmt.Sprintf("fault=%q\n", fault)+fixture)
	worker := filepath.Join(filepath.Dir(src), "worker.py")
	write(t, launch, fmt.Sprintf(`{"argv":[%q,"-I","-B",%q],"workers":%d,"timeout_ms":3000}`, py, worker, workers))
	s, err := Open(src, launch, tiny, "val")
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func TestOrderedRecovery(t *testing.T) {
	s := generated(t, "delay", 4)
	consume := func(depth int, step, n int, state *data.GridSamplerState) ([]string, data.GridSamplerState) {
		t.Helper()
		newCursor := func() *data.GridSampler {
			sampler, _ := data.NewGridSampler(s.Count, s.Seed)
			if state != nil {
				if err := sampler.Restore(*state, step, 2); err != nil {
					t.Fatal(err)
				}
			}
			return sampler
		}
		live := newCursor()
		p, err := s.Start(t.Context(), newCursor(), 2, depth, 12-step)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = p.Close() }()
		var rows []string
		for j := 0; j < n; j++ {
			b, e, err := p.Next()
			if err != nil {
				t.Fatal(err)
			}
			slots, epoch, _, _ := live.Next(2)
			if b.Count != len(slots) || e != epoch {
				t.Fatal(b.Count, e)
			}
			for k, v := range slots {
				if b.IDs[k] != fmt.Sprintf("%d:%d", epoch, v) || p.Sources()[k] != fmt.Sprint(v) {
					t.Fatal("wrong id")
				}
			}
			if b.Count == 1 && (b.Inputs[12] != 0 || b.PairedInputs[4] != 0 || b.Targets[6] != 0 || b.LossWeights[6] != 0 || b.IDs[1] != "") {
				t.Fatal("stale rows")
			}
			rows = append(rows, fmt.Sprint(b))
		}
		if n+step == 12 {
			if _, _, err := p.Next(); err != io.EOF {
				t.Fatal(err)
			}
		}
		if err := p.Close(); err != nil {
			t.Fatal(err)
		}
		stats := p.Stats()
		if stats.Slots != min(depth+1, 12-step) || depth == 4 && (stats.ReorderPeak < 1 || stats.ReorderPeak > depth) {
			t.Fatal(stats)
		}
		return rows, live.Snapshot()
	}
	all, _ := consume(0, 0, 12, nil)
	for _, n := range []int{3, 6} {
		a, saved := consume(4, 0, n, nil)
		b, _ := consume(1, n, 12-n, &saved)
		if !reflect.DeepEqual(append(a, b...), all) {
			t.Fatal("changed replay")
		}
	}
}

func TestWorkerFaults(t *testing.T) {
	for _, f := range []string{"runtime", "handshake", "id", "order", "source", "size", "length", "short", "nan", "target", "negative", "exit", "stall", "body", "duplicate", "stderr"} {
		t.Run(f, func(t *testing.T) {
			workers := 2
			if f == "duplicate" {
				// Force the next request onto the pipe containing the stale reply.
				workers = 1
			}
			s := generated(t, f, workers)
			if f == "handshake" || f == "stall" || f == "body" {
				s.timeout = 800 * time.Millisecond
			}
			sampler, _ := data.NewGridSampler(s.Count, s.Seed)
			start := time.Now()
			p, err := s.Start(t.Context(), sampler, 2, 1, 4)
			if err == nil {
				_, _, err = p.Next()
				if f == "duplicate" && err == nil {
					_, _, err = p.Next()
				}
				closeErr := p.Close()
				if err == nil {
					err = closeErr
				}
			}
			if f == "stderr" {
				if err != nil {
					t.Fatal(err)
				}
				return
			}
			if err == nil || time.Since(start) > 5*time.Second {
				t.Fatal(err)
			}
			if f != "runtime" && f != "handshake" && (!strings.Contains(err.Error(), "request=") || !strings.Contains(err.Error(), "slots=")) {
				t.Fatal(err)
			}
		})
	}
}

func TestCanceledPool(t *testing.T) {
	s := generated(t, "stall", 2)
	sampler, _ := data.NewGridSampler(s.Count, s.Seed)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	p, err := s.Start(ctx, sampler, 2, 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	cancel()
	_, _, err = p.Next()
	_ = p.Close()
	if !errors.Is(err, context.Canceled) || time.Since(start) > time.Second {
		t.Fatal(err)
	}
	for _, w := range p.workers {
		if w.cmd.ProcessState == nil {
			t.Fatal("worker not reaped")
		}
	}
}
