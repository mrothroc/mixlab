//go:build mlx && cgo && (darwin || linux)

package gpu

import "fmt"

// Differentiate the same weighted squared output as runGridReferenceCases,
// using direct OHWI indexing and no shared backend or shape inference.
func gridGroupedConvFixtures() []gridReferenceCase {
	const b = 2
	const h, w, in, out = 4, 7, 4, 6
	const kh, kw = 2, 3
	const oh, ow = 3, 3
	var fixtures []gridReferenceCase
	for _, groups := range []int{1, 2} {
		ci := in / groups
		tensors := []gridReferenceTensor{{Shape: []int{b, h, w, in}}, {Shape: []int{out, kh, kw, ci}}, {Shape: []int{out}}}
		grads := make([]gridReferenceTensor, len(tensors))
		for i := range tensors {
			n := 1
			for _, d := range tensors[i].Shape {
				n *= d
			}
			tensors[i].Data = make([]float32, n)
			for j := range tensors[i].Data {
				tensors[i].Data[j] = float32((j*37+i*13)%47-23) / 32
			}
			grads[i] = gridReferenceTensor{Shape: tensors[i].Shape, Data: make([]float32, n)}
		}
		x, k, bias := tensors[0].Data, tensors[1].Data, tensors[2].Data
		y, cot := make([]float32, b*oh*ow*out), make([]float32, b*oh*ow*out)
		for j := range y {
			c := j % out
			n, row, col := j/(oh*ow*out), j/(ow*out)%oh, j/out%ow
			edges := func(f func(int, int)) {
				for u := range kh {
					for v := range kw {
						for i := range ci {
							xi := ((n*h+row+u)*w+2*col+v)*in + c/(out/groups)*ci + i
							ki := ((c*kh+u)*kw+v)*ci + i
							f(xi, ki)
						}
					}
				}
			}
			y[j], cot[j] = bias[c], float32(j%13-6)/8
			edges(func(a, b int) { y[j] += x[a] * k[b] })
			dy := 2 * y[j] * cot[j] * cot[j] / float32(len(y))
			grads[2].Data[c] += dy
			edges(func(a, b int) { grads[0].Data[a] += dy * k[b]; grads[1].Data[b] += dy * x[a] })
		}
		params := []int{kh, kw, 1, 2, 0, 0, 1, 1}
		if groups != 1 {
			params = []int{1, 2, 0, 0, 1, 1, groups}
		}
		shape := []int{b, oh, ow, out}
		fixtures = append(fixtures, gridReferenceCase{Name: fmt.Sprintf("conv_groups_%d", groups), Op: "conv2d", Params: params, Weights: tensors, Grads: grads, Output: gridReferenceTensor{Shape: shape, Data: y}, Cotangent: gridReferenceTensor{Shape: shape, Data: cot}})
	}
	return fixtures
}
