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

// TestLeastSquaresComplexTinyLeadingEntry: a leading entry far below the rest of its column must not disturb the
// phase of the Householder reflector. The last heads are so small that their
// own magnitude has only a few bits.
func TestLeastSquaresComplexTinyLeadingEntry(t *testing.T) {
	const tolerance = 1e-15

	worst := 0.0

	for _, head := range []complex128{
		1e-310, -1e-310, 1e-310i, complex(3e-310, -4e-310), complex(1e-200, 1e-200),
		complex(5e-324, 5e-324), complex(-5e-324, 1e-323),
	} {
		a := []complex128{head, 1}

		x, err := linalg.SolveLeastSquaresComplex(a, 2, 1, a)
		if err != nil {
			t.Fatalf("head %v: %v", head, err)
		}

		deviation := cmplx.Abs(x[0] - 1)
		worst = math.Max(worst, deviation)

		if !(deviation <= tolerance) {
			t.Errorf("head %v: x = %v, want 1", head, x[0])
		}
	}

	t.Logf("worst deviation %.2g, tolerance %.2g", worst, tolerance)
}

// TestLeastSquaresLargeRightHandSide: right-hand sides up to the largest float64 have a representable solution
// whenever the solution itself is representable.
func TestLeastSquaresLargeRightHandSide(t *testing.T) {
	const tolerance = 1e-14

	worst := 0.0

	for _, size := range []float64{1e280, 1e300, 1e308, math.MaxFloat64} {
		// The columns are orthogonal, and b is size times the first.
		a := []float64{1, 1, 1, -1, 1, 1, 1, -1}
		b := []float64{size, size, size, size}

		x, err := linalg.SolveLeastSquares(a, 4, 2, b)
		if err != nil {
			t.Fatalf("real, size %g: %v", size, err)
		}

		// One element of the solution is size itself, so divide first.
		deviation := math.Max(math.Abs(x[0]/size-1), math.Abs(x[1]/size))

		ac := make([]complex128, len(a))
		for i, v := range a {
			ac[i] = complex(0, v)
		}

		// i·A·x = i·(size/2)·(1, 1, 1, 1)
		bc := make([]complex128, len(b))
		for i, v := range b {
			bc[i] = complex(0, v/2)
		}

		xc, err := linalg.SolveLeastSquaresComplex(ac, 4, 2, bc)
		if err != nil {
			t.Fatalf("complex, size %g: %v", size, err)
		}

		half := complex(size/2, 0)
		deviation = math.Max(deviation, math.Max(cmplx.Abs(xc[0]/half-1), cmplx.Abs(xc[1]/half)))
		worst = math.Max(worst, deviation)

		if !(deviation <= tolerance) {
			t.Errorf("size %g: x = %v and %v", size, x, xc)
		}
	}

	t.Logf("worst relative deviation %.2g, tolerance %.2g", worst, tolerance)
}

// TestLeastSquaresRankDeficientDoesNotAllocate: a caller that raises its
// damping until the matrix is accepted meets this error in a loop.
func TestLeastSquaresRankDeficientDoesNotAllocate(t *testing.T) {
	const rows, cols = 3, 2

	a := []float64{1, 1, 2, 2, 3, 3}

	ls, err := linalg.NewLeastSquares(rows, cols)
	if err != nil {
		t.Fatal(err)
	}

	if allocs := testing.AllocsPerRun(20, func() { err = ls.Factor(a) }); allocs != 0 {
		t.Errorf("real: a rejected Factor allocates %v times, want 0", allocs)
	}

	const message = "linalg: matrix is rank deficient: rank 1 of 2 columns"

	if !errors.Is(err, linalg.ErrRankDeficient) || err.Error() != message {
		t.Errorf("real: error %v, want %q", err, message)
	}

	ca := make([]complex128, len(a))
	for i, v := range a {
		ca[i] = complex(v, v)
	}

	cls, err := linalg.NewLeastSquaresComplex(rows, cols)
	if err != nil {
		t.Fatal(err)
	}

	if allocs := testing.AllocsPerRun(20, func() { err = cls.Factor(ca) }); allocs != 0 {
		t.Errorf("complex: a rejected Factor allocates %v times, want 0", allocs)
	}

	if !errors.Is(err, linalg.ErrRankDeficient) || err.Error() != message {
		t.Errorf("complex: error %v, want %q", err, message)
	}

	// An error that was kept does not change with the next factorisation.
	kept := err
	if err := cls.Factor(make([]complex128, rows*cols)); !errors.Is(err, linalg.ErrRankDeficient) {
		t.Errorf("zero matrix: error %v, want ErrRankDeficient", err)
	}

	if kept.Error() != message {
		t.Errorf("the earlier error now reads %q, want %q", kept, message)
	}
}
