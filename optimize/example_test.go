package optimize_test

import (
	"fmt"
	"math"

	"github.com/cwbudde/algo-linalg/optimize"
)

// Minimise Rosenbrock's function from the standard starting point.
func ExampleLBFGS() {
	objective := func(x, grad []float64) float64 {
		a := 1 - x[0]
		b := x[1] - x[0]*x[0]

		grad[0] = -2*a - 400*x[0]*b
		grad[1] = 200 * b

		return a*a + 100*b*b
	}

	x := []float64{-1.2, 1}

	result, err := optimize.LBFGS(objective, x, optimize.LBFGSOptions{})
	if err != nil {
		fmt.Println(err)

		return
	}

	fmt.Printf("x = %.6f, %v\n", x, result.Status)
	// Output: x = [1.000000 1.000000], gradient tolerance reached
}

// Fit A·exp(−t/τ) + N to samples of a decay over a noise floor. No Jacobian
// is supplied; it is formed by central differences.
func ExampleLevenbergMarquardt() {
	const samples = 200

	times := make([]float64, samples)
	values := make([]float64, samples)

	for i := range samples {
		times[i] = 0.01 * float64(i)
		values[i] = 2*math.Exp(-times[i]/0.3) + 0.05
	}

	// x = (A, τ, N)
	residual := func(x, r []float64) {
		for i, t := range times {
			r[i] = x[0]*math.Exp(-t/x[1]) + x[2] - values[i]
		}
	}

	x := []float64{1, 0.1, 0}

	result, err := optimize.LevenbergMarquardt(residual, nil, x, samples, optimize.LMOptions{})
	if err != nil {
		fmt.Println(err)

		return
	}

	fmt.Printf("A = %.6f, τ = %.6f, N = %.6f, converged: %v\n", x[0], x[1], x[2], result.Status.Converged())
	// Output: A = 2.000000, τ = 0.300000, N = 0.050000, converged: true
}
