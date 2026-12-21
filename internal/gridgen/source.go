// Package gridgen supplies a local, explicitly authorized paired-grid source.
// Opening a source verifies static replay inputs but never starts a worker.
package gridgen

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"time"

	"github.com/mrothroc/mixlab/data"
)

const (
	Version    = 1
	maxDraws   = 1 << 24
	maxControl = 1 << 20
	maxIndex   = 256 << 20
)

type descriptor struct {
	Version     int                        `json:"version"`
	Count       int                        `json:"examples_per_epoch"`
	Seed        *int64                     `json:"seed"`
	Index       string                     `json:"source_manifest"`
	Options     map[string]json.RawMessage `json:"options"`
	Environment map[string]string          `json:"environment"`
	Generator   string                     `json:"generator_sha256"`
}

type launcher struct {
	Argv      []string `json:"argv"`
	Workers   int      `json:"workers"`
	TimeoutMS int      `json:"timeout_ms"`
}

type inventory struct {
	Files    []string        `json:"files"`
	Metadata json.RawMessage `json:"metadata"`
}

type Source struct {
	Count    int
	Seed     int64
	Identity Identity
	geometry data.GridGeometry
	desc     descriptor
	launch   launcher
	timeout  time.Duration
}

// Identity contains named component digests, not paths or launcher arguments.
type Identity map[string]string

func digest(v any) string {
	h := sha256.New()
	if err := json.NewEncoder(h).Encode(v); err != nil {
		panic(err)
	} // typed values and previously decoded JSON only
	return hex.EncodeToString(h.Sum(nil))
}

func (id Identity) Hash() string { return digest(id) }

func (id Identity) Check(saved Identity) error {
	if len(saved) != len(id) {
		return fmt.Errorf("generated checkpoint identity missing or incompatible")
	}
	for _, k := range []string{"contract", "seed", "epoch length", "options", "generator", "environment", "index", "contents", "validation"} {
		if id[k] == "" || saved[k] != id[k] {
			return fmt.Errorf("generated dataset %s does not match checkpoint", k)
		}
	}
	return nil
}

func Seed(seed int64, epoch, slot int) string {
	raw := []byte("mixlab.draw.v1\x00")
	for _, v := range []uint64{uint64(seed), uint64(epoch), uint64(slot)} {
		raw = binary.LittleEndian.AppendUint64(raw, v)
	}
	h := sha256.Sum256(raw)
	return strconv.FormatUint(binary.LittleEndian.Uint64(h[:8]), 10)
}

func decode(r io.Reader, v any) error {
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	if err := dec.Decode(v); err != nil {
		return err
	}
	if dec.Decode(new(any)) != io.EOF {
		return fmt.Errorf("trailing JSON data")
	}
	return nil
}

func readFile(path string, limit int64, v any) error {
	info, err := os.Stat(path)
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() || info.Size() > limit {
		return fmt.Errorf("invalid file type or size: %s", path)
	}
	f, err := os.OpenFile(path, os.O_RDONLY|nonblock, 0)
	if err != nil {
		return err
	}
	defer func() { _ = f.Close() }()
	return decode(io.LimitReader(f, limit+1), v)
}

func fileHash(path string, root *os.Root, buf []byte) (string, error) {
	var f *os.File
	var err error
	if root == nil {
		f, err = os.OpenFile(path, os.O_RDONLY|nonblock, 0)
	} else {
		f, err = root.OpenFile(path, os.O_RDONLY|nonblock, 0)
	}
	if err != nil {
		return "", err
	}
	defer func() { _ = f.Close() }()
	stat, err := f.Stat()
	if err != nil {
		return "", err
	}
	if !stat.Mode().IsRegular() {
		return "", fmt.Errorf("expected regular file %s", path)
	}
	h := sha256.New()
	if _, err = io.CopyBuffer(h, struct{ io.Reader }{f}, buf); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func contentHashes(path string) (string, string, error) {
	var inv inventory
	if err := readFile(path, maxIndex, &inv); err != nil {
		return "", "", err
	}
	if len(inv.Files) == 0 {
		return "", "", fmt.Errorf("empty source inventory")
	}
	root, err := os.OpenRoot(filepath.Dir(path))
	if err != nil {
		return "", "", err
	}
	defer func() { _ = root.Close() }()
	buf := make([]byte, 128<<10)
	h := sha256.New()
	for _, name := range inv.Files {
		if !filepath.IsLocal(name) {
			return "", "", fmt.Errorf("nonlocal source path %q", name)
		}
		sum, err := fileHash(name, root, buf)
		if err != nil {
			return "", "", err
		}
		_, _ = io.WriteString(h, sum)
	}
	index, err := fileHash(path, nil, buf)
	return index, hex.EncodeToString(h.Sum(nil)), err
}

func Open(path, launchPath string, g data.GridGeometry, valHash string) (*Source, error) {
	if path == "" || launchPath == "" {
		return nil, fmt.Errorf("generated training requires both -generated-data and -generator-launcher")
	}
	if !g.Paired() || g.TargetChannels != 1 || valHash == "" {
		return nil, fmt.Errorf("generated data requires labeled paired grids and fixed validation")
	}
	if err := g.Validate(); err != nil {
		return nil, err
	}
	var d descriptor
	if err := readFile(path, maxControl, &d); err != nil {
		return nil, fmt.Errorf("generated data: %w", err)
	}
	if d.Version != Version || d.Seed == nil || d.Count < 1 || d.Count > maxDraws || d.Options == nil || len(d.Environment) == 0 || !filepath.IsLocal(d.Index) {
		return nil, fmt.Errorf("generated data requires version %d, seed, examples_per_epoch in [1,%d], local source_manifest, options and environment", Version, maxDraws)
	}
	for k, v := range d.Environment {
		if k == "" || v == "" {
			return nil, fmt.Errorf("invalid generated environment lock")
		}
	}
	var l launcher
	if err := readFile(launchPath, maxControl, &l); err != nil {
		return nil, fmt.Errorf("generator launcher: %w", err)
	}
	if l.TimeoutMS == 0 {
		l.TimeoutMS = 60000
	}
	if l.Workers < 1 || l.Workers > 32 || l.TimeoutMS < 1 || l.TimeoutMS > 3600000 {
		return nil, fmt.Errorf("generator launcher workers must be in [1,32], timeout_ms in [1,3600000]")
	}
	// V1 has a single recipe entrypoint. No free-form command switches can
	// silently change the sampling policy without changing the descriptor.
	a := l.Argv
	isScript := len(a) == 4 && slices.Equal(a[1:3], []string{"-I", "-B"})
	if (len(a) != 1 && !isScript) || !filepath.IsAbs(a[0]) || !filepath.IsAbs(a[len(a)-1]) {
		return nil, fmt.Errorf("generator argv requires an absolute executable or absolute Python, -I, -B and absolute script")
	}
	entry, err := fileHash(a[len(a)-1], nil, nil)
	if err != nil {
		return nil, fmt.Errorf("generator: %w", err)
	}
	if d.Generator != entry {
		return nil, fmt.Errorf("generator SHA-256 does not match generated data")
	}
	exe, err := fileHash(a[0], nil, nil)
	if err != nil {
		return nil, fmt.Errorf("generator executable: %w", err)
	}
	d.Index, err = filepath.Abs(filepath.Join(filepath.Dir(path), d.Index))
	if err != nil {
		return nil, err
	}
	index, contents, err := contentHashes(d.Index)
	if err != nil {
		return nil, fmt.Errorf("generated source inventory: %w", err)
	}
	identity := Identity{
		"contract": digest([]any{"generated-paired-v1", "grid-permutation-v1", "mixlab.draw.v1", Version, g}),
		"seed":     digest(*d.Seed), "epoch length": digest(d.Count), "options": digest(d.Options),
		"generator": entry, "environment": digest([]any{exe, d.Environment}),
		"index": index, "contents": contents, "validation": valHash,
	}
	return &Source{Count: d.Count, Seed: *d.Seed, Identity: identity, geometry: g, desc: d, launch: l, timeout: time.Duration(l.TimeoutMS) * time.Millisecond}, nil
}
