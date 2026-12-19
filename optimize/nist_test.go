package optimize_test

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/cwbudde/algo-linalg/optimize"
)

// The problems below are from the nonlinear regression collection of the NIST
// Statistical Reference Datasets (StRD), National Institute of Standards and
// Technology, Information Technology Laboratory,
// https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml. Data, starting
// values and certified values were transcribed from the files Misra1a.dat,
// Lanczos3.dat and BoxBOD.dat of that collection. The files give the certified
// values to eleven significant digits; NIST describes them as "best-available"
// solutions, obtained using 128-bit precision and confirmed by at least two
// different algorithms and software packages using analytic derivatives.

type nistProblem struct {
	name       string
	difficulty string
	x, y       []float64
	model      func(b []float64, x float64) float64
	// gradient stores the derivatives of the model with respect to b in row.
	gradient   func(b []float64, x float64, row []float64)
	starts     [][]float64
	certified  []float64
	sumSquares float64
}

// saturation is y = b1·(1 − exp(−b2·x)), the model of Misra1a and BoxBOD.
func saturation(b []float64, x float64) float64 { return b[0] * (1 - math.Exp(-b[1]*x)) }

func saturationGradient(b []float64, x float64, row []float64) {
	decay := math.Exp(-b[1] * x)
	row[0] = 1 - decay
	row[1] = b[0] * x * decay
}

// threeExponentials is y = b1·exp(−b2·x) + b3·exp(−b4·x) + b5·exp(−b6·x), the
// model of Lanczos3.
func threeExponentials(b []float64, x float64) float64 {
	return b[0]*math.Exp(-b[1]*x) + b[2]*math.Exp(-b[3]*x) + b[4]*math.Exp(-b[5]*x)
}

func threeExponentialsGradient(b []float64, x float64, row []float64) {
	for k := 0; k < 6; k += 2 {
		decay := math.Exp(-b[k+1] * x)
		row[k] = decay
		row[k+1] = -b[k] * x * decay
	}
}

var nistProblems = []nistProblem{
	{
		// Misra, D., NIST (1978). Dental Research Monomolecular Adsorption
		// Study. y = b1·(1 − exp(−b2·x)), 14 observations.
		name:       "Misra1a",
		difficulty: "lower",
		x:          []float64{77.6, 114.9, 141.1, 190.8, 239.9, 289.0, 332.8, 378.4, 434.8, 477.3, 536.8, 593.1, 689.1, 760.0},
		y:          []float64{10.07, 14.73, 17.94, 23.93, 29.61, 35.18, 40.02, 44.82, 50.76, 55.05, 61.01, 66.40, 75.47, 81.78},
		model:      saturation,
		gradient:   saturationGradient,
		starts:     [][]float64{{500, 1e-4}, {250, 5e-4}},
		certified:  []float64{2.3894212918e+02, 5.5015643181e-04},
		sumSquares: 1.2455138894e-01,
	},
	{
		// Lanczos, C. (1956). Applied Analysis. Englewood Cliffs, NJ:
		// Prentice Hall, pp. 272-280. A sum of three decaying exponentials,
		// y = b1·exp(−b2·x) + b3·exp(−b4·x) + b5·exp(−b6·x), 24 observations
		// generated to five digits.
		name:       "Lanczos3",
		difficulty: "lower",
		x: []float64{
			0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55,
			0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15,
		},
		y: []float64{
			2.5134, 2.0443, 1.6684, 1.3664, 1.1232, 0.9269, 0.7679, 0.6389, 0.5338, 0.4479, 0.3776, 0.3197,
			0.2720, 0.2325, 0.1997, 0.1723, 0.1493, 0.1301, 0.1138, 0.1000, 0.0883, 0.0783, 0.0698, 0.0624,
		},
		model:    threeExponentials,
		gradient: threeExponentialsGradient,
		starts:   [][]float64{{1.2, 0.3, 5.6, 5.5, 6.5, 7.6}, {0.5, 0.7, 3.6, 4.2, 4, 6.3}},
		certified: []float64{
			8.6816414977e-02, 9.5498101505e-01, 8.4400777463e-01,
			2.9515951832e+00, 1.5825685901e+00, 4.9863565084e+00,
		},
		sumSquares: 1.6117193594e-08,
	},
	{
		// Box, G. P., W. G. Hunter, and J. S. Hunter (1978). Statistics for
		// Experimenters. New York, NY: Wiley, pp. 483-487.
		// y = b1·(1 − exp(−b2·x)), 6 observations.
		name:       "BoxBOD",
		difficulty: "higher",
		x:          []float64{1, 2, 3, 5, 7, 10},
		y:          []float64{109, 149, 149, 191, 213, 224},
		model:      saturation,
		gradient:   saturationGradient,
		starts:     [][]float64{{1, 1}, {100, 0.75}},
		certified:  []float64{2.1380940889e+02, 5.4723748542e-01},
		sumSquares: 1.1680088766e+03,
	},
}

// TestLevenbergMarquardtReproducesNISTCertifiedValues runs every problem from
// both NIST starting points: with the analytic Jacobian and with central
// differences under the default tolerances, and with the analytic Jacobian
// under tolerances at the limit of the arithmetic.
//
// The certified residual sum of squares must be met to ten digits in every
// run. The parameters must agree to seven digits under the default tolerances
// and to nine under the tight ones, which is close to what the eleven
// published digits allow. Lanczos3 is the ill-conditioned problem, three
// decays with rates near 1, 3 and 5; it is the one that the default
// tolerances leave at eight digits. BoxBOD from its first start is the one
// that defeats many programs: the first steps overshoot to a plateau where b2
// has no influence.
//
// The differences run twice. Once with the default, which takes the
// magnitudes of the starting values as the typical sizes of the parameters.
// And once with a typical size of 1 for every parameter, to show what a wrong
// one costs: b2 of Misra1a is 5.5e-4, its difference step is then 6e-6, a
// hundredth of its size, and the truncation error of the differences leaves
// it with six to seven digits; the limit there is 1e-6.
func TestLevenbergMarquardtReproducesNISTCertifiedValues(t *testing.T) {
	for _, problem := range nistProblems {
		n := len(problem.certified)

		residual := func(b, r []float64) {
			for i, x := range problem.x {
				r[i] = problem.model(b, x) - problem.y[i]
			}
		}

		analytic := func(b, jac []float64) {
			for i, x := range problem.x {
				problem.gradient(b, x, jac[i*n:(i+1)*n])
			}
		}

		tight := optimize.LMOptions{GradientTolerance: 1e-14, FunctionTolerance: -1, StepTolerance: 1e-14}

		for index, start := range problem.starts {
			ones := make([]float64, n)
			for j := range ones {
				ones[j] = 1
			}

			variants := []struct {
				name     string
				jacobian optimize.JacobianFunc
				options  optimize.LMOptions
				limit    float64
			}{
				{"analytic", analytic, optimize.LMOptions{}, 1e-7},
				{"differences", nil, optimize.LMOptions{}, 1e-7},
				{"differences, typical size 1", nil, optimize.LMOptions{TypicalSize: ones}, 1e-6},
				{"analytic, tight", analytic, tight, 1e-9},
			}

			for _, variant := range variants {
				label := fmt.Sprintf("%s (%s difficulty) start %d, %s", problem.name, problem.difficulty, index+1, variant.name)
				b := slices.Clone(start)

				result, err := optimize.LevenbergMarquardt(residual, variant.jacobian, b, len(problem.x), variant.options)
				if err != nil {
					t.Errorf("%s: LevenbergMarquardt() = %v", label, err)

					continue
				}

				if !result.Status.Converged() {
					t.Errorf("%s: status %v, want a converged one", label, result.Status)
				}

				worst := 0.0
				for j, want := range problem.certified {
					worst = max(worst, math.Abs(b[j]-want)/math.Abs(want))
				}

				if worst > variant.limit {
					t.Errorf("%s: largest relative parameter error %.3g, want < %g (got %v)", label, worst, variant.limit, b)
				}

				squares := math.Abs(result.SumSquares-problem.sumSquares) / problem.sumSquares
				if squares > 1e-10 {
					t.Errorf("%s: Σr² = %.11g, certified %.11g", label, result.SumSquares, problem.sumSquares)
				}

				t.Logf("%s: %d iterations, %d evaluations, status %v, max relative parameter error %.3g, Σr² off by %.3g",
					label, result.Iterations, result.Evaluations, result.Status, worst, squares)
			}
		}
	}
}
