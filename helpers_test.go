package linalg_test

import (
	"math"
	"math/cmplx"
	"math/rand/v2"
	"testing"
)

// newRand returns a generator with a fixed seed, so that every test sees the
// same matrices on every run.
func newRand(seed uint64) *rand.Rand {
	return rand.New(rand.NewPCG(seed, 0x9e3779b97f4a7c15))
}

// randomReal returns a rows×cols row-major matrix with entries in [-1, 1).
func randomReal(rng *rand.Rand, rows, cols int) []float64 {
	out := make([]float64, rows*cols)
	for i := range out {
		out[i] = 2*rng.Float64() - 1
	}

	return out
}

// randomComplex returns a rows×cols row-major matrix whose real and imaginary
// parts lie in [-1, 1).
func randomComplex(rng *rand.Rand, rows, cols int) []complex128 {
	out := make([]complex128, rows*cols)
	for i := range out {
		out[i] = complex(2*rng.Float64()-1, 2*rng.Float64()-1)
	}

	return out
}

// randomSPD returns a well-conditioned symmetric positive-definite n×n matrix,
// MᵀM + n·I.
func randomSPD(rng *rand.Rand, n int) []float64 {
	m := randomReal(rng, n, n)
	out := make([]float64, n*n)

	for i := range n {
		for j := range n {
			sum := 0.0
			for k := range n {
				sum += m[k*n+i] * m[k*n+j]
			}

			out[i*n+j] = sum
		}

		out[i*n+i] += float64(n)
	}

	return out
}

// randomHPD returns a well-conditioned Hermitian positive-definite n×n matrix,
// MᴴM + n·I.
func randomHPD(rng *rand.Rand, n int) []complex128 {
	m := randomComplex(rng, n, n)
	out := make([]complex128, n*n)

	for i := range n {
		for j := range n {
			var sum complex128
			for k := range n {
				sum += cmplx.Conj(m[k*n+i]) * m[k*n+j]
			}

			out[i*n+j] = sum
		}

		out[i*n+i] += complex(float64(n), 0)
	}

	return out
}

// randomHermitian returns an indefinite Hermitian n×n matrix.
func randomHermitian(rng *rand.Rand, n int) []complex128 {
	out := make([]complex128, n*n)

	for i := range n {
		out[i*n+i] = complex(2*rng.Float64()-1, 0)

		for j := range i {
			value := complex(2*rng.Float64()-1, 2*rng.Float64()-1)
			out[i*n+j] = value
			out[j*n+i] = cmplx.Conj(value)
		}
	}

	return out
}

// mulReal returns A·x for a rows×cols row-major A.
func mulReal(a []float64, rows, cols int, x []float64) []float64 {
	out := make([]float64, rows)

	for i := range rows {
		sum := 0.0
		for j := range cols {
			sum += a[i*cols+j] * x[j]
		}

		out[i] = sum
	}

	return out
}

// mulComplex returns A·x for a rows×cols row-major A.
func mulComplex(a []complex128, rows, cols int, x []complex128) []complex128 {
	out := make([]complex128, rows)

	for i := range rows {
		var sum complex128
		for j := range cols {
			sum += a[i*cols+j] * x[j]
		}

		out[i] = sum
	}

	return out
}

// mulAdjointReal returns Aᵀ·r for a rows×cols row-major A.
func mulAdjointReal(a []float64, rows, cols int, r []float64) []float64 {
	out := make([]float64, cols)

	for i := range rows {
		for j := range cols {
			out[j] += a[i*cols+j] * r[i]
		}
	}

	return out
}

// mulAdjointComplex returns Aᴴ·r for a rows×cols row-major A.
func mulAdjointComplex(a []complex128, rows, cols int, r []complex128) []complex128 {
	out := make([]complex128, cols)

	for i := range rows {
		for j := range cols {
			out[j] += cmplx.Conj(a[i*cols+j]) * r[i]
		}
	}

	return out
}

func normReal(x []float64) float64 {
	sum := 0.0
	for _, v := range x {
		sum += v * v
	}

	return math.Sqrt(sum)
}

func normComplex(x []complex128) float64 {
	sum := 0.0
	for _, v := range x {
		sum += real(v)*real(v) + imag(v)*imag(v)
	}

	return math.Sqrt(sum)
}

func subReal(a, b []float64) []float64 {
	out := make([]float64, len(a))
	for i := range a {
		out[i] = a[i] - b[i]
	}

	return out
}

func subComplex(a, b []complex128) []complex128 {
	out := make([]complex128, len(a))
	for i := range a {
		out[i] = a[i] - b[i]
	}

	return out
}

// worst tracks the largest value a test has seen, so the log shows the margin
// that the assertions leave.
type worst struct {
	value float64
}

func (w *worst) add(v float64) {
	if v > w.value || math.IsNaN(v) {
		w.value = v
	}
}

func (w *worst) report(t *testing.T, what string) {
	t.Helper()
	t.Logf("worst %s: %.3g", what, w.value)
}
