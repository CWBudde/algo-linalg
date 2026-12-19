package linalg_test

import (
	"errors"
	"math"
	"math/cmplx"
	"strconv"
	"testing"

	"github.com/cwbudde/algo-linalg"
)

// TestLeastSquaresRejectsDependentColumnsInTinySystems makes the second column
// three times the first, which costs one rounding per entry. With two or three
// rows the reflector alone leaves more than rows·ε of such a column, so the
// rank test must not be finer than that.
func TestLeastSquaresRejectsDependentColumnsInTinySystems(t *testing.T) {
	const trials = 20000

	for _, shape := range [][2]int{{2, 2}, {3, 2}, {3, 3}, {4, 3}} {
		rows, cols := shape[0], shape[1]
		rng := newRand(uint64(4100 + 10*rows + cols))

		accepted, acceptedComplex := 0, 0

		for range trials {
			a := randomReal(rng, rows, cols)
			c := randomComplex(rng, rows, cols)

			for i := range rows {
				a[i*cols+1] = 3 * a[i*cols]
				c[i*cols+1] = 3 * c[i*cols]
			}

			if _, err := linalg.SolveLeastSquares(a, rows, cols, make([]float64, rows)); !errors.Is(err, linalg.ErrRankDeficient) {
				accepted++
			}

			if _, err := linalg.SolveLeastSquaresComplex(c, rows, cols, make([]complex128, rows)); !errors.Is(err, linalg.ErrRankDeficient) {
				acceptedComplex++
			}
		}

		if accepted > 0 || acceptedComplex > 0 {
			t.Errorf("%d×%d: %d real and %d complex matrices of %d with a dependent column were accepted",
				rows, cols, accepted, acceptedComplex, trials)
		}
	}
}

// TestCholeskyRejectsMostSingularGramMatrices factors MᵀM with fewer rows in M
// than columns. Such a matrix is positive semi-definite and exactly singular;
// its last pivots are rounding noise of either sign, and where the leading
// block is ill-conditioned the noise is amplified. A factorisation without
// pivoting cannot catch every case; the pivot test catches the ones where the
// pivot is noise by its size alone. Without the test 7 % of these matrices
// are factored, with it 0.5 %.
func TestCholeskyRejectsMostSingularGramMatrices(t *testing.T) {
	const trials = 2000

	accepted, acceptedComplex := 0, 0

	for trial := range trials {
		rng := newRand(uint64(5200 + trial))
		n := 3 + trial%6
		rank := 1 + trial%(n-1)

		m := randomReal(rng, rank, n)
		mc := randomComplex(rng, rank, n)
		a := make([]float64, n*n)
		h := make([]complex128, n*n)

		for i := range n {
			for j := range n {
				for k := range rank {
					a[i*n+j] += m[k*n+i] * m[k*n+j]
					h[i*n+j] += cmplx.Conj(mc[k*n+i]) * mc[k*n+j]
				}
			}
		}

		if err := linalg.Cholesky(a, n); !errors.Is(err, linalg.ErrNotPositiveDefinite) {
			accepted++
		}

		if err := linalg.CholeskyComplex(h, n); !errors.Is(err, linalg.ErrNotPositiveDefinite) {
			acceptedComplex++
		}
	}

	t.Logf("factored: %d real and %d complex singular matrices of %d", accepted, acceptedComplex, trials)

	if limit := trials / 100; accepted > limit || acceptedComplex > limit {
		t.Errorf("%d real and %d complex singular matrices of %d were factored, want at most %d",
			accepted, acceptedComplex, trials, limit)
	}
}

// TestCholeskyRejectsAPivotOfRoundingSize pins the pivot test itself: the
// last pivot of this matrix is 8ε of its diagonal entry.
func TestCholeskyRejectsAPivotOfRoundingSize(t *testing.T) {
	const tiny = 8 * 0x1p-52

	// L = [[1, 0], [1, √tiny]], so A = [[1, 1], [1, 1 + tiny]].
	a := []float64{1, 0, 1, 1 + tiny}
	if err := linalg.Cholesky(a, 2); !errors.Is(err, linalg.ErrNotPositiveDefinite) {
		t.Errorf("Cholesky() = %v, want ErrNotPositiveDefinite", err)
	}

	h := []complex128{1, 0, complex(0, 1), 1 + tiny}
	if err := linalg.CholeskyComplex(h, 2); !errors.Is(err, linalg.ErrNotPositiveDefinite) {
		t.Errorf("CholeskyComplex() = %v, want ErrNotPositiveDefinite", err)
	}

	// 64ε is above the tolerance of 16ε.
	a = []float64{1, 0, 1, 1 + 8*tiny}
	if err := linalg.Cholesky(a, 2); err != nil {
		t.Errorf("Cholesky() = %v for a pivot of 64ε", err)
	}
}

// TestCholeskyAcceptsIllConditionedMatrices checks the other side of the
// pivot test: a matrix with a condition number of 1e12 is still factored.
func TestCholeskyAcceptsIllConditionedMatrices(t *testing.T) {
	const n = 8

	for seed := range uint64(20) {
		rng := newRand(6300 + seed)
		q := randomUnitaryRows(rng, n)

		h := make([]complex128, n*n)
		a := make([]float64, n*n)

		for i := range n {
			for j := range n {
				for k := range n {
					weight := math.Pow(10, -12*float64(k)/float64(n-1))
					h[i*n+j] += q[k*n+i] * complex(weight, 0) * cmplx.Conj(q[k*n+j])
					a[i*n+j] += real(q[k*n+i]) * weight * real(q[k*n+j])
				}
			}

			// The real matrix is built from the real parts of a unitary
			// basis, which need not span; the loading keeps it at 1e-12.
			a[i*n+i] += 1e-12
		}

		if err := linalg.CholeskyComplex(h, n); err != nil {
			t.Errorf("seed %d: CholeskyComplex() = %v at a condition number of 1e12", seed, err)
		}

		if err := linalg.Cholesky(a, n); err != nil {
			t.Errorf("seed %d: Cholesky() = %v", seed, err)
		}
	}
}

// TestHugeDimensionsAreAnErrorNotAPanic passes a dimension whose square wraps
// around to zero, with an empty slice that would then seem to fit.
func TestHugeDimensionsAreAnErrorNotAPanic(t *testing.T) {
	if strconv.IntSize < 64 {
		t.Skip("needs a 64-bit int")
	}

	huge := 1 << (strconv.IntSize / 2)

	results := map[string]error{
		"Cholesky":             linalg.Cholesky(nil, huge),
		"CholeskyComplex":      linalg.CholeskyComplex(nil, huge),
		"CholeskySolve":        linalg.CholeskySolve(nil, huge, nil, huge),
		"CholeskySolveComplex": linalg.CholeskySolveComplex(nil, huge, nil, huge),
		"AddDiagonal":          linalg.AddDiagonal(nil, huge, 1),
		"AddDiagonalComplex":   linalg.AddDiagonalComplex(nil, huge, 1),
		"EigenHermitian":       linalg.EigenHermitian(nil, huge, make([]float64, 0), nil),
	}

	_, results["NewLeastSquares"] = linalg.NewLeastSquares(huge, huge)
	_, results["NewLeastSquaresComplex"] = linalg.NewLeastSquaresComplex(huge, huge)
	_, results["SolveLeastSquares"] = linalg.SolveLeastSquares(nil, huge, huge, nil)
	_, results["SolveLeastSquaresComplex"] = linalg.SolveLeastSquaresComplex(nil, huge, huge, nil)

	for name, err := range results {
		if !errors.Is(err, linalg.ErrDimension) {
			t.Errorf("%s with n = 2^%d: %v, want ErrDimension", name, strconv.IntSize/2, err)
		}
	}
}

// TestLeastSquaresReportsAColumnNormThatOverflows uses a column whose entries
// are finite but whose Euclidean norm is not.
func TestLeastSquaresReportsAColumnNormThatOverflows(t *testing.T) {
	a := []float64{1e308, 1e308, 1e308, 1e308}

	if _, err := linalg.SolveLeastSquares(a, 4, 1, make([]float64, 4)); !errors.Is(err, linalg.ErrNonFinite) {
		t.Errorf("SolveLeastSquares() = %v, want ErrNonFinite", err)
	}
}
