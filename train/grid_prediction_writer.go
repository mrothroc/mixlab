package train

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/mrothroc/mixlab/arch"
	"github.com/mrothroc/mixlab/data"
)

type gridPredictionRecord struct {
	ID   string `json:"id"`
	File string `json:"file"`
}

type gridMapOutput struct {
	Name      string `json:"name"`
	Directory string `json:"directory"`
	Shape     []int  `json:"shape"` // CHW, as stored.
	binding   string
}

// All maps share the original ID-to-filename index. Only numeric names enter
// paths; neither an activation name nor a record ID is a filesystem component.
type gridPredictionWriter struct {
	root    string
	outputs []gridMapOutput
	records []gridPredictionRecord
}

func newGridPredictionWriter(root string, decls []arch.TensorDecl, features []string) (*gridPredictionWriter, error) {
	if len(decls) != 1+len(features) || decls[0].Name != "predictions" {
		return nil, fmt.Errorf("grid prediction output count or order mismatch")
	}
	w := &gridPredictionWriter{root: root, records: []gridPredictionRecord{}}
	for i, d := range decls {
		s := d.Shape
		m := gridMapOutput{binding: d.Name, Shape: []int{s[3], s[1], s[2]}}
		if i > 0 {
			m.Name = features[i-1]
			m.Directory = fmt.Sprintf("features/%04d", i-1)
			if err := os.MkdirAll(filepath.Join(root, m.Directory), 0755); err != nil {
				return nil, err
			}
		}
		w.outputs = append(w.outputs, m)
	}
	return w, nil
}

func (w *gridPredictionWriter) writeBatch(b data.GridBatch, outputs map[string][]float32) error {
	start := len(w.records)
	for row := 0; row < b.Count; row++ {
		name := fmt.Sprintf("%08d.npy", len(w.records))
		w.records = append(w.records, gridPredictionRecord{b.IDs[row], name})
	}
	for _, m := range w.outputs {
		values := outputs[m.binding]
		channels, pixels := m.Shape[0], m.Shape[1]*m.Shape[2]
		chw := make([]float32, pixels*channels)
		for row, record := range w.records[start:] {
			for c := range channels {
				for j := range pixels {
					chw[c*pixels+j] = values[(row*pixels+j)*channels+c]
				}
			}
			if err := writeGridNPY(filepath.Join(w.root, m.Directory, record.File), m.Shape, chw); err != nil {
				return err
			}
		}
	}
	return nil
}

func (w *gridPredictionWriter) writeIndexes() error {
	write := func(name string, index any) error {
		meta, err := json.MarshalIndent(index, "", "  ")
		if err != nil {
			return err
		}
		return os.WriteFile(filepath.Join(w.root, name), append(meta, '\n'), 0644)
	}
	if len(w.outputs) > 1 {
		if err := write("features.json", struct {
			Format   string          `json:"format"`
			Layout   string          `json:"layout"`
			DType    string          `json:"dtype"`
			Features []gridMapOutput `json:"features"`
		}{"mixlab.grid_features.v1", "CHW", "float32", w.outputs[1:]}); err != nil {
			return err
		}
	}
	return write("predictions.json", struct {
		Format  string                 `json:"format"`
		Units   string                 `json:"units"`
		Records []gridPredictionRecord `json:"records"`
	}{"mixlab.grid_predictions.v1", "model", w.records})
}
