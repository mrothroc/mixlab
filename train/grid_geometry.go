package train

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"sort"

	"github.com/mrothroc/mixlab/arch"
	"github.com/mrothroc/mixlab/data"
)

// Prediction-only records do not carry target dimensions. Bind them, and
// checkpoint compatibility, to the selected graph output, not either input.
func modelGridGeometry(cfg *ArchConfig) (data.GridGeometry, error) {
	if !cfg.GridEnabled() || cfg.DenseRegression == nil {
		return data.GridGeometry{}, fmt.Errorf("grid dataset requires a grid model")
	}
	i := cfg.InputAdapter
	g := data.GridGeometry{Channels: i.Channels, Height: i.Height, Width: i.Width, VectorDim: i.VectorDim, TargetChannels: cfg.DenseRegression.TargetChannels}
	if z := i.PairedGrid; z != nil {
		p, err := arch.BuildGridIRProgram(cfg, false)
		if err != nil {
			return g, err
		}
		shape := p.Outputs[0].Shape
		g.PairedChannels, g.PairedHeight, g.PairedWidth = z.Channels, z.Height, z.Width
		g.TargetHeight, g.TargetWidth = shape[1], shape[2]
	}
	return g, nil
}

func checkGridGeometry(cfg *ArchConfig, g data.GridGeometry, targets bool) error {
	want, err := modelGridGeometry(cfg)
	if err != nil {
		return err
	}
	if !targets && (!want.Paired() || g.TargetChannels == 0) {
		want.TargetChannels, want.TargetHeight, want.TargetWidth = g.TargetChannels, 0, 0
	}
	if g != want {
		return fmt.Errorf("grid dataset geometry %+v does not match model %+v", g, want)
	}
	return nil
}

func pairedGridSignature(cfg *ArchConfig) (string, error) {
	if !cfg.GridEnabled() || cfg.InputAdapter.PairedGrid == nil {
		return "", nil
	}
	g, err := modelGridGeometry(cfg)
	if err != nil {
		return "", err
	}
	sig := fmt.Sprintf("v1:%dx%dx%d+%dx%dx%d->%dx%dx%d:%s", g.Channels, g.Height, g.Width, g.PairedChannels, g.PairedHeight, g.PairedWidth, g.TargetChannels, g.TargetHeight, g.TargetWidth, cfg.DenseRegression.Loss)
	// Bind roles, not declaration/branch order. Mean and sigma have identical shapes.
	if norms := cfg.GridSpatialNorms(); len(norms) > 0 {
		sort.Slice(norms, func(i, j int) bool { return norms[i].Mean < norms[j].Mean })
		b, err := json.Marshal(norms)
		if err != nil {
			return "", err
		}
		sig += fmt.Sprintf(":spatial_bn_v1:%x", sha256.Sum256(b))
	}
	return sig, nil
}

func checkGridTrainingBatch(b data.GridBatch) error {
	if !b.Geometry.Paired() {
		return nil
	}
	h, w := b.Geometry.ResponseSize()
	for _, weight := range b.LossWeights[:b.Count*h*w] {
		if weight > 0 {
			return nil
		}
	}
	return fmt.Errorf("paired grid training batch has no positive loss weights (records %v)", b.IDs)
}
