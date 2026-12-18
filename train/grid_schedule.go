package train

import "math"

const gridEpochLog = "grid_epoch_log"

type gridEpochSchedule struct {
	InitialLR float32 `json:"initial_lr"`
	FinalLR   float32 `json:"final_lr"`
	Epochs    int     `json:"epochs"`
}

// The reader supplies zero-based epochs. Both endpoints are inclusive.
func (s gridEpochSchedule) At(epoch int) float32 {
	if epoch >= s.Epochs-1 {
		return s.FinalLR
	}
	fraction := float64(epoch) / float64(s.Epochs-1)
	return float32(float64(s.InitialLR) * math.Pow(float64(s.FinalLR)/float64(s.InitialLR), fraction))
}

// Only the consumed batch determines an epoch change. Prefetch can be ahead.
func gridBatchLR(s trainingScheduler, step, epoch int) float32 {
	if d, ok := s.(gridEpochSchedule); ok {
		return d.At(epoch)
	}
	return s.At(step)
}
