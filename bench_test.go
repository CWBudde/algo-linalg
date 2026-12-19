package linalg_test

import (
	"fmt"
	"testing"

	"github.com/cwbudde/algo-linalg"
)

// The benchmarks time the in-place and workspace routines the way a hot loop
// calls them: buffers are made once outside the loop, and every iteration
// refills them, factors and solves. They report allocations so that the claim
// "does not allocate" stays visible.

func BenchmarkCholeskySolve(b *testing.B) {
	for _, n := range []int{16, 128} {
		rng := newRand(uint64(n))
		a := randomSPD(rng, n)
		rhs := randomReal(rng, n, 1)
		l := make([]float64, n*n)
		x := make([]float64, n)

		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			b.ReportAllocs()

			for b.Loop() {
				copy(l, a)
				copy(x, rhs)

				if linalg.Cholesky(l, n) != nil || linalg.CholeskySolve(l, n, x, 1) != nil {
					b.Fatal("unexpected error")
				}
			}
		})
	}
}

func BenchmarkCholeskySolveComplex(b *testing.B) {
	for _, n := range []int{16, 128} {
		rng := newRand(uint64(n))
		a := randomHPD(rng, n)
		rhs := randomComplex(rng, n, 1)
		l := make([]complex128, n*n)
		x := make([]complex128, n)

		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			b.ReportAllocs()

			for b.Loop() {
				copy(l, a)
				copy(x, rhs)

				if linalg.CholeskyComplex(l, n) != nil || linalg.CholeskySolveComplex(l, n, x, 1) != nil {
					b.Fatal("unexpected error")
				}
			}
		})
	}
}

var benchmarkShapes = [][2]int{{64, 8}, {512, 32}}

func BenchmarkLeastSquares(b *testing.B) {
	for _, shape := range benchmarkShapes {
		rows, cols := shape[0], shape[1]
		rng := newRand(uint64(rows))
		a := randomReal(rng, rows, cols)
		rhs := randomReal(rng, rows, 1)
		x := make([]float64, cols)

		ls, err := linalg.NewLeastSquares(rows, cols)
		if err != nil {
			b.Fatal(err)
		}

		b.Run(fmt.Sprintf("%dx%d", rows, cols), func(b *testing.B) {
			b.ReportAllocs()

			for b.Loop() {
				if ls.Factor(a) != nil || ls.Solve(x, rhs) != nil {
					b.Fatal("unexpected error")
				}
			}
		})
	}
}

func BenchmarkLeastSquaresComplex(b *testing.B) {
	for _, shape := range benchmarkShapes {
		rows, cols := shape[0], shape[1]
		rng := newRand(uint64(rows))
		a := randomComplex(rng, rows, cols)
		rhs := randomComplex(rng, rows, 1)
		x := make([]complex128, cols)

		ls, err := linalg.NewLeastSquaresComplex(rows, cols)
		if err != nil {
			b.Fatal(err)
		}

		b.Run(fmt.Sprintf("%dx%d", rows, cols), func(b *testing.B) {
			b.ReportAllocs()

			for b.Loop() {
				if ls.Factor(a) != nil || ls.Solve(x, rhs) != nil {
					b.Fatal("unexpected error")
				}
			}
		})
	}
}

// BenchmarkSolveLeastSquares is the one-call form, for comparison: it makes a
// workspace and a result on every call.
func BenchmarkSolveLeastSquares(b *testing.B) {
	for _, shape := range benchmarkShapes {
		rows, cols := shape[0], shape[1]
		rng := newRand(uint64(rows))
		a := randomReal(rng, rows, cols)
		rhs := randomReal(rng, rows, 1)

		b.Run(fmt.Sprintf("%dx%d", rows, cols), func(b *testing.B) {
			b.ReportAllocs()

			for b.Loop() {
				if _, err := linalg.SolveLeastSquares(a, rows, cols, rhs); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkEigenHermitian(b *testing.B) {
	for _, n := range []int{8, 32} {
		rng := newRand(uint64(n))
		a := randomHermitian(rng, n)
		work := make([]complex128, n*n)
		values := make([]float64, n)
		vectors := make([]complex128, n*n)

		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			b.ReportAllocs()

			for b.Loop() {
				copy(work, a)

				if linalg.EigenHermitian(work, n, values, vectors) != nil {
					b.Fatal("unexpected error")
				}
			}
		})
	}
}
