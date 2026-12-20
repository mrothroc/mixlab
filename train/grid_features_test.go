package train

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/mrothroc/mixlab/arch"
	"github.com/mrothroc/mixlab/data"
)

func TestGridFeaturesValidateBeforeIO(t *testing.T) {
	out := filepath.Join(t.TempDir(), "result")
	for _, names := range [][]string{{"net.x"}, {"net.k1"}, {"net.zrelu1", ""}, {"net.zrelu1", "net.zrelu1"}} {
		err := RunPredictGrid(PredictGridOptions{
			ConfigPath: "../examples/grid_matching_tiny.json", Input: "missing-manifest", SafetensorsLoad: "missing-checkpoint",
			Output: out, Features: names,
		})
		if err == nil || !strings.Contains(err.Error(), "grid feature") {
			t.Fatalf("expected feature validation before input loading, got %v for %q", err, names)
		}
	}
	if _, err := os.Stat(out); !os.IsNotExist(err) {
		t.Fatalf("published invalid output: %v", err)
	}
}

func TestGridFeaturesWriterCHWAndNumericPaths(t *testing.T) {
	dir := t.TempDir()
	root := filepath.Join(dir, "out")
	decls := []arch.TensorDecl{
		{Name: "predictions", Shape: []int{2, 1, 1, 1}},
		{Name: "internal", Shape: []int{2, 1, 3, 2}},
	}
	writer, err := newGridPredictionWriter(root, decls, []string{"net.a/../../escape"})
	if err != nil {
		t.Fatal(err)
	}
	b := data.GridBatch{BatchSize: 2, Count: 1, IDs: []string{"../record", "padding"}}
	if err := writer.writeBatch(b, map[string][]float32{
		"predictions": {42, -1},
		"internal":    {1, 4, 2, 5, 3, 6, -1, -1, -1, -1, -1, -1},
	}); err != nil {
		t.Fatal(err)
	}
	if err := writer.writeIndexes(); err != nil {
		t.Fatal(err)
	}
	featureDir := filepath.Join(root, "features", "0000")
	want := filepath.Join(dir, "expected.npy")
	if err := writeGridNPY(want, []int{2, 1, 3}, []float32{1, 2, 3, 4, 5, 6}); err != nil {
		t.Fatal(err)
	}
	read := func(path string) []byte {
		t.Helper()
		b, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	if !bytes.Equal(read(filepath.Join(featureDir, "00000000.npy")), read(want)) {
		t.Fatal("feature not written in CHW order")
	}
	if files, err := os.ReadDir(featureDir); err != nil || len(files) != 1 {
		t.Fatal(files, err)
	}
	if _, err := os.Stat(filepath.Join(dir, "record")); !os.IsNotExist(err) {
		t.Fatal("record ID escaped the output directory")
	}
}
