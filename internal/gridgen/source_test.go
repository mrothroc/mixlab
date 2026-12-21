package gridgen

import (
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/mrothroc/mixlab/data"
)

var tiny = data.GridGeometry{Channels: 1, Height: 3, Width: 4, PairedChannels: 1, PairedHeight: 2, PairedWidth: 2, TargetChannels: 1, TargetHeight: 2, TargetWidth: 3}

func write(t *testing.T, path, body string) string {
	t.Helper()
	if err := os.WriteFile(path, []byte(body), 0600); err != nil {
		t.Fatal(err)
	}
	return path
}

func inputs(t *testing.T, script string) (string, string, string) {
	t.Helper()
	d := t.TempDir()
	frame := write(t, filepath.Join(d, "image"), "content")
	write(t, filepath.Join(d, "index.json"), `{"files":["image"],"metadata":{}}`)
	source := write(t, filepath.Join(d, "source.json"), fmt.Sprintf(`{"version":1,"examples_per_epoch":11,"seed":42,"source_manifest":"index.json","options":{},"environment":{"fixture":"1"},"generator_sha256":"%x"}`, sha256.Sum256([]byte(script))))
	worker := write(t, filepath.Join(d, "worker.py"), script)
	launch := write(t, filepath.Join(d, "launch.json"), fmt.Sprintf(`{"argv":["/usr/bin/true","-I","-B",%q],"workers":2}`, worker))
	return source, launch, frame
}

func TestStaticContract(t *testing.T) {
	src, launch, frame := inputs(t, "not executed")
	read := func() *Source {
		s, err := Open(src, launch, tiny, "validation")
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	s := read()
	if s.Count != 11 || s.Seed != 42 || Seed(42, 2, 7) != "3318356368438333014" {
		t.Fatal(s)
	}
	b, _ := os.ReadFile(launch)
	write(t, launch, strings.Replace(string(b), `"workers":2`, `"workers":4,"timeout_ms":120000`, 1))
	if err := read().Identity.Check(s.Identity); err != nil {
		t.Fatal(err)
	}
	write(t, frame, "changed")
	diff := read()
	if err := diff.Identity.Check(s.Identity); err == nil || !strings.Contains(err.Error(), "contents") || diff.Identity.Hash() == s.Identity.Hash() {
		t.Fatal(err)
	}
	write(t, filepath.Join(filepath.Dir(frame), "worker.py"), "changed")
	if _, err := Open(src, launch, tiny, "validation"); err == nil || !strings.Contains(err.Error(), "generator") {
		t.Fatal(err)
	}
}

func TestRejectDescriptor(t *testing.T) {
	src, launch, frame := inputs(t, "no")
	for _, pair := range [][2]string{{src, ""}, {"", launch}, {src, src}} {
		if _, err := Open(pair[0], pair[1], tiny, "val"); err == nil {
			t.Fatal("missing or ambiguous local launcher")
		}
	}
	body, _ := os.ReadFile(src)
	for _, change := range [][2]string{{`"seed":42,`, ""}, {`"seed":42`, `"argv":["echo"]`}, {"11,", "0,"}, {"11,", "9223372036854775807,"}, {`"version":1`, `"version":2`}, {`"options":{}`, `"options":null`}} {
		write(t, src, strings.Replace(string(body), change[0], change[1], 1))
		if _, err := Open(src, launch, tiny, "validation"); err == nil {
			t.Fatal(change)
		}
	}
	write(t, src, string(body))
	write(t, filepath.Join(filepath.Dir(frame), "index.json"), `{"files":["../unexpected"]}`)
	if _, err := Open(src, launch, tiny, "validation"); err == nil {
		t.Fatal("traversal")
	}
}

func TestComponentMismatches(t *testing.T) {
	src, launcher, _ := inputs(t, "worker")
	body, err := os.ReadFile(src)
	if err != nil {
		t.Fatal(err)
	}
	base, err := Open(src, launcher, tiny, "val")
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct{ field, from, to string }{
		{"seed", `"seed":42`, `"seed":0`},
		{"epoch length", `"examples_per_epoch":11`, `"examples_per_epoch":10`},
		{"options", `"options":{}`, `"options":{"flip":true}`},
		{"environment", `"fixture":"1"`, `"fixture":"2"`},
		{"validation", "", ""},
		{"contract", "", ""},
		{"index", "", ""},
	} {
		val, g := "val", tiny
		switch tc.field {
		case "validation":
			val = "other"
		case "contract":
			g.Width++
		case "index":
			write(t, filepath.Join(filepath.Dir(src), "index.json"), `{"files":["image"],"metadata":{"label":0}}`)
		}
		write(t, src, strings.Replace(string(body), tc.from, tc.to, 1))
		next, e := Open(src, launcher, g, val)
		if e != nil {
			t.Fatal(e)
		}
		if e = next.Identity.Check(base.Identity); e == nil || !strings.Contains(e.Error(), tc.field) {
			t.Fatalf("expected mismatch for %s: %v", tc.field, e)
		}
	}
}
