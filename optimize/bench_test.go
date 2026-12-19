package optimize_test

import (
	"testing"

	"github.com/cwbudde/algo-linalg/optimize"
)

// BenchmarkLevenbergMarquardtDecay is the fit the solver was written for: one
// and two decays over a noise floor, a few thousand noisy samples, analytic
// Jacobian. The allocations are those of one call; none depend on the number
// of iterations.
func BenchmarkLevenbergMarquardtDecay(b *testing.B) {
	cases := []struct {
		name  string
		truth []float64
		start []float64
		count int
		span  float64
	}{
		{"slopes=1/samples=2000", []float64{2, 0.3, 0.05}, []float64{1, 0.1, 0}, 2000, 1.5},
		{"slopes=2/samples=4000", []float64{1, 0.1, 0.3, 0.5, 0.01}, []float64{0.8, 0.07, 0.5, 0.7, 0}, 4000, 2.5},
	}

	for _, tc := range cases {
		model := newDecay(tc.truth, tc.count, tc.span, 0.01, 1)
		x := make([]float64, len(tc.start))

		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()

			for b.Loop() {
				copy(x, tc.start)

				result, err := optimize.LevenbergMarquardt(model.residual, model.jacobian, x, tc.count, optimize.LMOptions{})
				if err != nil || !result.Status.Converged() {
					b.Fatalf("status %v, error %v", result.Status, err)
				}
			}
		})
	}
}

func BenchmarkLBFGSRosenbrock(b *testing.B) {
	const n = 100

	start := rosenbrockStart(n)
	x := make([]float64, n)

	b.ReportAllocs()

	for b.Loop() {
		copy(x, start)

		result, err := optimize.LBFGS(rosenbrock, x, optimize.LBFGSOptions{})
		if err != nil || !result.Status.Converged() {
			b.Fatalf("status %v, error %v", result.Status, err)
		}
	}
}
