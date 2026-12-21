package gridgen

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"math"
	"slices"

	"github.com/mrothroc/mixlab/data"
)

type schema struct {
	Version int     `json:"version"`
	Layout  string  `json:"layout"`
	Dtype   string  `json:"dtype"`
	Shapes  [][]int `json:"shapes"`
}

type initMessage struct {
	schema
	BatchSize int                        `json:"batch_size"`
	Index     string                     `json:"source_manifest"`
	Options   map[string]json.RawMessage `json:"options"`
}

type ready struct {
	schema
	Generator   string            `json:"generator_sha256"`
	Environment map[string]string `json:"environment"`
}

type request struct {
	Seq   int      `json:"request"`
	Epoch int      `json:"epoch"`
	Slots []int    `json:"slots"`
	Seeds []string `json:"seeds"`
}

type response struct {
	Seq     *int     `json:"request"`
	Epoch   *int     `json:"epoch"`
	Slots   []int    `json:"slots"`
	Sources []string `json:"sources"`
	Lengths []int    `json:"lengths"`
}

func send(w io.Writer, msg any) error {
	b, err := json.Marshal(msg)
	if err != nil {
		return err
	}
	if len(b) > maxControl {
		return fmt.Errorf("generator control exceeds %d bytes", maxControl)
	}
	if err = binary.Write(w, binary.LittleEndian, uint32(len(b))); err != nil {
		return err
	}
	_, err = w.Write(b)
	return err
}

func receive(r io.Reader, msg any) error {
	var n uint32
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return err
	}
	if n == 0 || n > maxControl {
		return fmt.Errorf("invalid generator control length %d", n)
	}
	buf := make([]byte, n)
	if _, err := io.ReadFull(r, buf); err != nil {
		return err
	}
	return decode(bytes.NewReader(buf), msg)
}

func (w *worker) handshake(s *Source, batchSize int) error {
	g := s.geometry
	y := []int{g.TargetHeight, g.TargetWidth, g.TargetChannels}
	format := schema{Version, "NHWC", "f32le", [][]int{{g.Height, g.Width, g.Channels}, {g.PairedHeight, g.PairedWidth, g.PairedChannels}, y, y}}
	if err := send(w.in, initMessage{format, batchSize, s.desc.Index, s.desc.Options}); err != nil {
		return err
	}
	var got ready
	if err := receive(w.out, &got); err != nil {
		return err
	}
	if got.Version != Version || got.Dtype != format.Dtype || got.Layout != format.Layout || !slices.EqualFunc(got.Shapes, format.Shapes, slices.Equal[[]int]) {
		return fmt.Errorf("generator protocol or geometry mismatch")
	}
	if s.desc.Generator != got.Generator || !maps.Equal(s.desc.Environment, got.Environment) {
		return fmt.Errorf("generator code or runtime environment mismatch")
	}
	return nil
}

type delivery struct {
	req     request
	batch   *data.GridBatch
	sources []string
}

func planes(b *data.GridBatch) [4][]float32 {
	return [4][]float32{b.Inputs, b.PairedInputs, b.Targets, b.LossWeights}
}

func (w *worker) exchange(d *delivery) error {
	if err := send(w.in, d.req); err != nil {
		return err
	}
	var res response
	if err := receive(w.out, &res); err != nil {
		return err
	}
	b := d.batch
	n := len(d.req.Slots)
	if res.Seq == nil || *res.Seq != d.req.Seq || res.Epoch == nil || *res.Epoch != d.req.Epoch ||
		!slices.Equal(res.Slots, d.req.Slots) || len(res.Sources) != n {
		return fmt.Errorf("response ID, epoch or ordered draws do not match")
	}
	for _, s := range res.Sources {
		if len(s) == 0 || len(s) > 256 {
			return fmt.Errorf("invalid source identifier")
		}
	}
	// Sizes are derived exclusively from the validated model and real row count.
	a := planes(b)
	if len(res.Lengths) != len(a) {
		return fmt.Errorf("expected %d planes", len(a))
	}
	for i, p := range a {
		if res.Lengths[i] != len(p)/b.BatchSize*n*4 {
			return fmt.Errorf("incorrect plane %d byte length", i)
		}
	}
	for i, p := range a {
		end := res.Lengths[i] / 4
		clear(p[end:])
		if err := w.readPlane(p[:end]); err != nil {
			return fmt.Errorf("plane %d: %w", i, err)
		}
	}
	if err := data.ValidateGridMaps(b.Targets, b.LossWeights); err != nil {
		return err
	}
	clear(b.IDs)
	for i, slot := range d.req.Slots {
		b.IDs[i] = fmt.Sprintf("%d:%d", d.req.Epoch, slot)
	}
	d.sources = res.Sources
	b.Count = n
	return nil
}

func (w *worker) readPlane(dst []float32) error {
	for pos := 0; pos < len(dst); {
		size := min(len(w.scratch)/4, len(dst)-pos)
		if _, err := io.ReadFull(w.out, w.scratch[:size*4]); err != nil {
			return err
		}
		for i := 0; i < size; i++ {
			bits := binary.LittleEndian.Uint32(w.scratch[4*i:])
			if bits&0x7f800000 == 0x7f800000 {
				return fmt.Errorf("nonfinite element %d", pos+i)
			}
			dst[pos+i] = math.Float32frombits(bits)
		}
		pos += size
	}
	return nil
}
