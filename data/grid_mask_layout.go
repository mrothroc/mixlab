package data

import "fmt"

const GridShardTargetMaskMagic = 20261204
const GridShardTargetMaskFormat = "mixlab_grid_shard_v3"

func gridShardFormat(version int) string {
	switch version {
	case 1:
		return GridShardFormat
	case 2:
		return GridShardVectorFormat
	case 3:
		return GridShardTargetMaskFormat
	case 4:
		return GridShardPairFormat
	default:
		return ""
	}
}

// Version 3 has its own magic so older readers reject it instead of misreading
// independent mask planes as a single shared plane.
func gridShardHeaderSupported(magic, version int) bool {
	switch magic {
	case GridShardMagic:
		return version == 1 || version == 2
	case GridShardTargetMaskMagic:
		return version == 3
	case GridShardPairMagic:
		return version == 4
	default:
		return false
	}
}

func gridMaskPlaneCount(version, targets, stored int) (int, error) {
	if version < 3 {
		if targets == 0 {
			return 0, nil
		}
		return 1, nil
	}
	if targets == 0 && stored == 0 || targets > 0 && (stored == 1 || stored == targets) {
		return stored, nil
	}
	return 0, fmt.Errorf("invalid grid mask_channels %d for %d targets", stored, targets)
}

func gridMaskBytes(pixels int64, planes int) int64 {
	return ((pixels + 7) / 8) * int64(planes)
}

func decodeGridMasks(bits []byte, pixels, targets, planes int, out []float32) error {
	stride := (pixels + 7) / 8
	for plane := 0; plane < planes; plane++ {
		if pixels%8 != 0 && bits[(plane+1)*stride-1]>>uint(pixels%8) != 0 {
			return fmt.Errorf("grid mask plane %d has nonzero padding bits", plane)
		}
	}
	for c := 0; c < targets; c++ {
		plane := c
		if planes == 1 {
			plane = 0
		}
		for pixel := 0; pixel < pixels; pixel++ {
			out[pixel*targets+c] = float32((bits[plane*stride+pixel/8] >> uint(pixel%8)) & 1)
		}
	}
	return nil
}

func (d *GridDataset) checkShard(s *GridShard) error {
	if s.Geometry != d.Geometry || s.DType != d.DType || gridShardFormat(s.Version) != d.format {
		return fmt.Errorf("grid shard/manifest geometry, dtype or format mismatch")
	}
	return nil
}
