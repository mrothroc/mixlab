package train

import (
	"fmt"
	"math"

	"github.com/mrothroc/mixlab/data"
)

type gridMetrics struct {
	SSE, UnmaskedSSE     float64
	Count, UnmaskedCount int64
	WeightedBCE          float64
	Pairs                int64
}

func (m gridMetrics) MaskedMSE() float64  { return m.SSE / float64(m.Count) }
func (m gridMetrics) MaskedRMSE() float64 { return math.Sqrt(m.MaskedMSE()) }
func (m gridMetrics) Loss() float64 {
	if m.Pairs > 0 {
		return m.WeightedBCE / float64(m.Pairs)
	}
	return m.MaskedMSE()
}

// Both selectors are minimized. Legacy grids report MSE but select on RMSE.
func (m gridMetrics) SelectionScore() float64 {
	if m.Pairs > 0 {
		return m.Loss()
	}
	return m.MaskedRMSE()
}

func (m gridMetrics) String(scale float64) string {
	if m.Pairs > 0 {
		return fmt.Sprintf("weighted_bce_logits=%g records=%d weighted_pixels=%d", m.Loss(), m.Pairs, m.Count)
	}
	u := math.Sqrt(m.UnmaskedSSE / float64(m.UnmaskedCount))
	return fmt.Sprintf("masked_rmse=%g unmasked_rmse=%g scaled_masked_rmse=%g scaled_unmasked_rmse=%g count=%d unmasked_count=%d", m.MaskedRMSE(), u, scale*m.MaskedRMSE(), scale*u, m.Count, m.UnmaskedCount)
}
func (m *gridMetrics) add(b data.GridBatch, pred []float32) error {
	if len(pred) != len(b.Targets) {
		return fmt.Errorf("grid prediction size mismatch")
	}
	h, w := b.Geometry.ResponseSize()
	n := b.Count * h * w * b.Geometry.TargetChannels
	if b.Geometry.Paired() {
		if len(b.LossWeights) != len(pred) || n > len(pred) {
			return fmt.Errorf("grid response/weight size mismatch")
		}
		// Accumulate the numerator across the split, not batch means. A real
		// pair with zero total weight still contributes to the denominator.
		for j, value := range pred[:n] {
			s := float64(value)
			if math.IsNaN(s) || math.IsInf(s, 0) {
				return fmt.Errorf("non-finite grid prediction at response index %d", j)
			}
			if b.LossWeights[j] == 0 {
				continue
			}
			if b.Targets[j] == 1 {
				s = -s
			}
			m.WeightedBCE += float64(b.LossWeights[j]) * (max(s, 0) + math.Log1p(math.Exp(-math.Abs(s))))
			m.Count++
		}
		m.Pairs += int64(b.Count)
		return nil
	}
	for j := 0; j < n; j++ {
		d := float64(pred[j]) - float64(b.Targets[j])
		s := d * d
		if math.IsNaN(s) || math.IsInf(s, 0) {
			return fmt.Errorf("non-finite grid prediction")
		}
		m.UnmaskedSSE += s
		m.UnmaskedCount++
		if b.LossMask[j] > 0 {
			m.SSE += s
			m.Count++
		}
	}
	return nil
}
func evaluateGridDataset(cfg *ArchConfig, t GPUTrainer, ds *data.GridDataset) (gridMetrics, error) {
	m := gridMetrics{}
	e, ok := t.(interface {
		EvaluateObjectiveGPUWithOutputs(objectiveBatch, int, int, []string) (float32, error)
	})
	if !ok {
		return m, fmt.Errorf("trainer cannot evaluate grid predictions")
	}
	bs := cfg.Training.BatchSize
	reader, err := data.NewGridBatchReader(ds, cfg.Training.GridLoader.EffectiveReadWorkers(bs))
	if err != nil {
		return m, err
	}
	defer func() { _ = reader.Close() }()
	b, err := data.NewGridBatch(ds.Geometry, bs)
	if err != nil {
		return m, err
	}
	ids := make([]int, bs)
	g := ds.Geometry
	h, w := g.ResponseSize()
	for start := 0; start < ds.Len(); start += bs {
		n := min(bs, ds.Len()-start)
		for j := 0; j < n; j++ {
			ids[j] = start + j
		}
		if err := reader.ReadInto(ids[:n], &b); err != nil {
			return m, err
		}
		if _, err = e.EvaluateObjectiveGPUWithOutputs(objectiveBatch{grid: &b}, bs, 0, []string{"predictions"}); err != nil {
			return m, err
		}
		p, err := readTrainerOutput(t, "predictions", []int{bs, h, w, g.TargetChannels})
		if err != nil {
			return m, err
		}
		if err = m.add(b, p); err != nil {
			return m, err
		}
	}
	if m.Count == 0 {
		return m, fmt.Errorf("grid validation split has zero valid target values")
	}
	return m, nil
}
