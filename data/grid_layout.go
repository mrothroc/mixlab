package data

import (
	"fmt"
	"math"
)

const GridShardPairMagic = 20261217
const GridShardPairFormat = "mixlab_grid_shard_v4"

func (g GridGeometry) Paired() bool { return g.PairedChannels != 0 }

// ValidateGridMaps applies the paired-grid contract after finite FP32 decoding.
func ValidateGridMaps(targets, weights []float32) error {
	if len(targets) != len(weights) {
		return fmt.Errorf("grid response and weight sizes differ")
	}
	for j, target := range targets {
		if target != 0 && target != 1 {
			return fmt.Errorf("grid target %d must be binary", j)
		}
		if weights[j] < 0 {
			return fmt.Errorf("negative grid loss weight at %d", j)
		}
	}
	return nil
}

// ResponseSize returns the stored spatial extent, not an inference shape.
// Input-only paired records have no response payload.
func (g GridGeometry) ResponseSize() (int, int) {
	if g.Paired() {
		return g.TargetHeight, g.TargetWidth
	}
	return g.Height, g.Width
}

// Compute only after Validate. All counts are per record in decoded floats.
type gridPayload struct{ x, z, y, mask, weights, v int }

func (g GridGeometry) payload() gridPayload {
	h, w := g.ResponseSize()
	p := gridPayload{x: g.Height * g.Width * g.Channels, y: h * w * g.TargetChannels, v: g.VectorDim}
	if g.Paired() {
		p.z = g.PairedHeight * g.PairedWidth * g.PairedChannels
		p.weights = p.y
	} else {
		p.mask = p.y
	}
	return p
}
func (p gridPayload) elements() int64 { return int64(p.x + p.z + p.y + p.mask + p.weights + p.v) }
func (g GridGeometry) encodedSize(width, planes int) int64 {
	p := g.payload()
	return int64(p.x+p.z+p.y)*int64(width) + int64(p.weights+p.v)*4 + gridMaskBytes(int64(g.Height*g.Width), planes)
}

func (g GridGeometry) validatePair() error {
	if !g.Paired() {
		if g.PairedWidth != 0 || g.PairedHeight != 0 || g.TargetHeight != 0 || g.TargetWidth != 0 {
			return fmt.Errorf("unexpected secondary or target dimensions on unpaired grid")
		}
		return nil
	}
	if g.VectorDim != 0 || g.TargetChannels > 1 || (g.TargetChannels == 0 && (g.TargetWidth != 0 || g.TargetHeight != 0)) {
		return fmt.Errorf("invalid paired grid vector or target geometry")
	}
	for _, shape := range [][3]int{{g.PairedHeight, g.PairedWidth, g.PairedChannels}, {g.TargetHeight, g.TargetWidth, g.TargetChannels}} {
		if shape[2] == 0 {
			continue
		}
		n := 1
		for _, d := range shape {
			if d <= 0 || n > math.MaxInt32/d {
				return fmt.Errorf("invalid or overflowing paired geometry %+v", shape)
			}
			n *= d
		}
	}
	if g.encodedSize(4, 0) > 512<<20 {
		return fmt.Errorf("paired grid record exceeds 512 MiB limit")
	}
	return nil
}
