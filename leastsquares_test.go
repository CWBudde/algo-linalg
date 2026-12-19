package linalg_test

import (
	"errors"
	"math"
	"math/cmplx"
	"slices"
	"testing"

	"github.com/cwbudde/algo-linalg"
)

var leastSquaresShapes = [][2]int{{1, 1}, {2, 1}, {3, 3}, {7, 4}, {40, 12}, {200, 30}, {64, 64}}

func TestLeastSquaresRecoversConsistentSystems(t *testing.T) {
	var worstError worst

	for _, shape := range leastSquaresShapes {
		rows, cols := shape[0], shape[1]

		for seed := range uint64(3) {
			rng := newRand(1000*uint64(rows) + 10*uint64(cols) + seed)
			a := randomReal(rng, rows, cols)
			want := randomReal(rng, cols, 1)
			b := mulReal(a, rows, cols, want)

			x, err := linalg.SolveLeastSquares(a, rows, cols, b)
			if err != nil {
				t.Fatalf("%dx%d seed=%d: SolveLeastSquares() = %v", rows, cols, seed, err)
			}

			relative := normReal(subReal(x, want)) / normReal(want)

			// The square 64×64 case is a random matrix with a condition number
			// in the thousands; the over-determined ones are far better.
			limit := 1e-10
			if relative > limit {
				t.Errorf("%dx%d seed=%d: relative error %.3g, want < %g", rows, cols, seed, relative, limit)
			}

			worstError.add(relative)
		}
	}

	worstError.report(t, "relative error ‖x−x₀‖/‖x₀‖")
}

func TestLeastSquaresComplexRecoversConsistentSystems(t *testing.T) {
	var worstError worst

	for _, shape := range leastSquaresShapes {
		rows, cols := shape[0], shape[1]

		for seed := range uint64(3) {
			rng := newRand(5000 + 1000*uint64(rows) + 10*uint64(cols) + seed)
			a := randomComplex(rng, rows, cols)
			want := randomComplex(rng, cols, 1)
			b := mulComplex(a, rows, cols, want)

			x, err := linalg.SolveLeastSquaresComplex(a, rows, cols, b)
			if err != nil {
				t.Fatalf("%dx%d seed=%d: SolveLeastSquaresComplex() = %v", rows, cols, seed, err)
			}

			relative := normComplex(subComplex(x, want)) / normComplex(want)
			if relative > 1e-10 {
				t.Errorf("%dx%d seed=%d: relative error %.3g, want < 1e-10", rows, cols, seed, relative)
			}

			worstError.add(relative)
		}
	}

	worstError.report(t, "relative error ‖x−x₀‖/‖x₀‖")
}

// TestLeastSquaresResidualIsOrthogonalToTheColumns checks the defining
// property of the minimiser of an inconsistent system: Aᴴ(b − A·x) = 0.
func TestLeastSquaresResidualIsOrthogonalToTheColumns(t *testing.T) {
	var worstReal, worstComplex worst

	for _, shape := range [][2]int{{5, 2}, {40, 12}, {200, 30}, {300, 60}} {
		rows, cols := shape[0], shape[1]
		rng := newRand(uint64(31*rows + cols))

		a := randomReal(rng, rows, cols)
		b := randomReal(rng, rows, 1)

		x, err := linalg.SolveLeastSquares(a, rows, cols, b)
		if err != nil {
			t.Fatal(err)
		}

		r := subReal(b, mulReal(a, rows, cols, x))
		if normReal(r) < 0.1*normReal(b) {
			t.Fatalf("%dx%d: the system is nearly consistent, the test is void", rows, cols)
		}

		measure := normReal(mulAdjointReal(a, rows, cols, r)) / (normReal(a) * normReal(r))
		if measure > 1e-13 {
			t.Errorf("%dx%d: ‖Aᵀr‖/(‖A‖‖r‖) = %.3g, want < 1e-13", rows, cols, measure)
		}

		worstReal.add(measure)

		ca := randomComplex(rng, rows, cols)
		cb := randomComplex(rng, rows, 1)

		cx, err := linalg.SolveLeastSquaresComplex(ca, rows, cols, cb)
		if err != nil {
			t.Fatal(err)
		}

		cr := subComplex(cb, mulComplex(ca, rows, cols, cx))

		measure = normComplex(mulAdjointComplex(ca, rows, cols, cr)) / (normComplex(ca) * normComplex(cr))
		if measure > 1e-13 {
			t.Errorf("%dx%d: ‖Aᴴr‖/(‖A‖‖r‖) = %.3g, want < 1e-13", rows, cols, measure)
		}

		worstComplex.add(measure)
	}

	worstReal.report(t, "real ‖Aᵀr‖/(‖A‖‖r‖)")
	worstComplex.report(t, "complex ‖Aᴴr‖/(‖A‖‖r‖)")
}

// vandermonde returns the rows×cols matrix with entries t_i^j for rows points
// spread evenly over [0, 1].
func vandermonde(rows, cols int) []float64 {
	a := make([]float64, rows*cols)

	for i := range rows {
		point := float64(i) / float64(rows-1)
		power := 1.0

		for j := range cols {
			a[i*cols+j] = power
			power *= point
		}
	}

	return a
}

// TestLeastSquaresBeatsTheNormalEquations fits a polynomial of degree 9 in the
// monomial basis. The Vandermonde matrix is moderately ill-conditioned; the
// normal equations square its condition number, and the Cholesky solution
// loses the digits that the QR solution keeps.
func TestLeastSquaresBeatsTheNormalEquations(t *testing.T) {
	const (
		rows = 60
		cols = 10
	)

	a := vandermonde(rows, cols)

	want := make([]float64, cols)
	for j := range want {
		want[j] = 1 + float64(j%3)
	}

	b := mulReal(a, rows, cols, want)

	x, err := linalg.SolveLeastSquares(a, rows, cols, b)
	if err != nil {
		t.Fatalf("SolveLeastSquares() = %v", err)
	}

	qrError := normReal(subReal(x, want)) / normReal(want)

	// The same problem through AᵀA·x = Aᵀb.
	gram := make([]float64, cols*cols)

	for i := range cols {
		for j := range cols {
			sum := 0.0
			for k := range rows {
				sum += a[k*cols+i] * a[k*cols+j]
			}

			gram[i*cols+j] = sum
		}
	}

	normalError := math.Inf(1)
	solution := mulAdjointReal(a, rows, cols, b)

	if linalg.Cholesky(gram, cols) == nil && linalg.CholeskySolve(gram, cols, solution, 1) == nil {
		normalError = normReal(subReal(solution, want)) / normReal(want)
	}

	t.Logf("relative error: QR %.3g, normal equations %.3g", qrError, normalError)

	if qrError > 1e-8 {
		t.Errorf("QR relative error %.3g, want < 1e-8", qrError)
	}

	if normalError < 1000*qrError {
		t.Errorf("normal equations (%.3g) are not clearly worse than QR (%.3g): the test is void",
			normalError, qrError)
	}
}

// TestLeastSquaresHandlesBadlyScaledColumns checks that a column of very
// different magnitude is not mistaken for a dependent one.
func TestLeastSquaresHandlesBadlyScaledColumns(t *testing.T) {
	const (
		rows = 30
		cols = 5
	)

	rng := newRand(77)
	a := randomReal(rng, rows, cols)
	scales := []float64{1, 1e-9, 1e6, 1e-3, 1e9}

	for i := range rows {
		for j := range cols {
			a[i*cols+j] *= scales[j]
		}
	}

	want := []float64{1, 1e9, 1e-6, 1e3, 1e-9}
	b := mulReal(a, rows, cols, want)

	x, err := linalg.SolveLeastSquares(a, rows, cols, b)
	if err != nil {
		t.Fatalf("SolveLeastSquares() = %v", err)
	}

	for j := range cols {
		if math.Abs(x[j]-want[j]) > 1e-9*math.Abs(want[j]) {
			t.Errorf("x[%d] = %v, want %v", j, x[j], want[j])
		}
	}
}

func TestLeastSquaresReportsRankDeficiency(t *testing.T) {
	const (
		rows = 12
		cols = 5
	)

	rng := newRand(5)

	// Column 3 is a combination of columns 0 and 1.
	a := randomReal(rng, rows, cols)
	for i := range rows {
		a[i*cols+3] = 2*a[i*cols] - a[i*cols+1]
	}

	ls, err := linalg.NewLeastSquares(rows, cols)
	if err != nil {
		t.Fatal(err)
	}

	if err := ls.Factor(a); !errors.Is(err, linalg.ErrRankDeficient) {
		t.Fatalf("Factor() = %v, want ErrRankDeficient", err)
	}

	if ls.Rank() != cols-1 {
		t.Errorf("Rank() = %d, want %d", ls.Rank(), cols-1)
	}

	x := make([]float64, cols)
	if err := ls.Solve(x, make([]float64, rows)); !errors.Is(err, linalg.ErrRankDeficient) {
		t.Errorf("Solve() after a failed Factor() = %v, want ErrRankDeficient", err)
	}

	if err := ls.Factor(make([]float64, rows*cols)); !errors.Is(err, linalg.ErrRankDeficient) {
		t.Errorf("Factor() of the zero matrix = %v, want ErrRankDeficient", err)
	}

	if ls.Rank() != 0 {
		t.Errorf("Rank() of the zero matrix = %d, want 0", ls.Rank())
	}

	// A column of zeros is dependent whatever the others are.
	withZero := randomReal(rng, rows, cols)
	for i := range rows {
		withZero[i*cols+1] = 0
	}

	if err := ls.Factor(withZero); !errors.Is(err, linalg.ErrRankDeficient) {
		t.Errorf("Factor() with a zero column = %v, want ErrRankDeficient", err)
	}

	if ls.Rank() != cols-1 {
		t.Errorf("Rank() with a zero column = %d, want %d", ls.Rank(), cols-1)
	}

	// The workspace recovers with the next full-rank matrix.
	full := randomReal(rng, rows, cols)
	if err := ls.Factor(full); err != nil {
		t.Fatalf("Factor() of a full-rank matrix = %v", err)
	}

	if ls.Rank() != cols {
		t.Errorf("Rank() = %d, want %d", ls.Rank(), cols)
	}

	if _, err := linalg.SolveLeastSquares(a, rows, cols, make([]float64, rows)); !errors.Is(err, linalg.ErrRankDeficient) {
		t.Errorf("SolveLeastSquares() = %v, want ErrRankDeficient", err)
	}

	ca := randomComplex(rng, rows, cols)
	for i := range rows {
		ca[i*cols+2] = complex(0, 1) * ca[i*cols+4]
	}

	cls, err := linalg.NewLeastSquaresComplex(rows, cols)
	if err != nil {
		t.Fatal(err)
	}

	if err := cls.Factor(ca); !errors.Is(err, linalg.ErrRankDeficient) {
		t.Fatalf("complex Factor() = %v, want ErrRankDeficient", err)
	}

	if cls.Rank() != cols-1 {
		t.Errorf("complex Rank() = %d, want %d", cls.Rank(), cols-1)
	}

	cx := make([]complex128, cols)
	if err := cls.Solve(cx, make([]complex128, rows)); !errors.Is(err, linalg.ErrRankDeficient) {
		t.Errorf("complex Solve() after a failed Factor() = %v, want ErrRankDeficient", err)
	}

	if _, err := linalg.SolveLeastSquaresComplex(ca, rows, cols, make([]complex128, rows)); !errors.Is(err, linalg.ErrRankDeficient) {
		t.Errorf("SolveLeastSquaresComplex() = %v, want ErrRankDeficient", err)
	}
}

// TestLeastSquaresWorkspaceIsReusable factors two matrices in turn and solves
// several right-hand sides with each; inputs must stay untouched.
func TestLeastSquaresWorkspaceIsReusable(t *testing.T) {
	const (
		rows = 20
		cols = 6
	)

	rng := newRand(9)

	ls, err := linalg.NewLeastSquares(rows, cols)
	if err != nil {
		t.Fatal(err)
	}

	if ls.Rows() != rows || ls.Cols() != cols {
		t.Fatalf("shape %dx%d, want %dx%d", ls.Rows(), ls.Cols(), rows, cols)
	}

	x := make([]float64, cols)

	for round := range 3 {
		a := randomReal(rng, rows, cols)
		keep := slices.Clone(a)

		if err := ls.Factor(a); err != nil {
			t.Fatal(err)
		}

		if !slices.Equal(a, keep) {
			t.Fatal("Factor() modified its matrix")
		}

		for range 2 {
			b := randomReal(rng, rows, 1)
			keepB := slices.Clone(b)

			if err := ls.Solve(x, b); err != nil {
				t.Fatal(err)
			}

			if !slices.Equal(b, keepB) {
				t.Fatal("Solve() modified its right-hand side")
			}

			fresh, err := linalg.SolveLeastSquares(a, rows, cols, b)
			if err != nil {
				t.Fatal(err)
			}

			if !slices.Equal(x, fresh) {
				t.Errorf("round %d: the reused workspace and a fresh one disagree", round)
			}
		}
	}

	cls, err := linalg.NewLeastSquaresComplex(rows, cols)
	if err != nil {
		t.Fatal(err)
	}

	if cls.Rows() != rows || cls.Cols() != cols {
		t.Fatalf("complex shape %dx%d, want %dx%d", cls.Rows(), cls.Cols(), rows, cols)
	}

	cx := make([]complex128, cols)

	for round := range 3 {
		a := randomComplex(rng, rows, cols)
		keep := slices.Clone(a)
		b := randomComplex(rng, rows, 1)
		keepB := slices.Clone(b)

		if err := cls.Factor(a); err != nil {
			t.Fatal(err)
		}

		if err := cls.Solve(cx, b); err != nil {
			t.Fatal(err)
		}

		if !slices.Equal(a, keep) || !slices.Equal(b, keepB) {
			t.Fatal("the complex workspace modified its input")
		}

		fresh, err := linalg.SolveLeastSquaresComplex(a, rows, cols, b)
		if err != nil {
			t.Fatal(err)
		}

		if !slices.Equal(cx, fresh) {
			t.Errorf("round %d: the reused complex workspace and a fresh one disagree", round)
		}
	}
}

func TestLeastSquaresRejectsBadInput(t *testing.T) {
	nan, inf := math.NaN(), math.Inf(1)

	for _, shape := range [][2]int{{0, 0}, {0, 1}, {1, 0}, {2, 3}, {-1, 1}, {3, -1}} {
		if _, err := linalg.NewLeastSquares(shape[0], shape[1]); !errors.Is(err, linalg.ErrDimension) {
			t.Errorf("NewLeastSquares(%d, %d) = %v, want ErrDimension", shape[0], shape[1], err)
		}

		if _, err := linalg.NewLeastSquaresComplex(shape[0], shape[1]); !errors.Is(err, linalg.ErrDimension) {
			t.Errorf("NewLeastSquaresComplex(%d, %d) = %v, want ErrDimension", shape[0], shape[1], err)
		}

		if _, err := linalg.SolveLeastSquares(nil, shape[0], shape[1], nil); !errors.Is(err, linalg.ErrDimension) {
			t.Errorf("SolveLeastSquares(%d, %d) = %v, want ErrDimension", shape[0], shape[1], err)
		}

		if _, err := linalg.SolveLeastSquaresComplex(nil, shape[0], shape[1], nil); !errors.Is(err, linalg.ErrDimension) {
			t.Errorf("SolveLeastSquaresComplex(%d, %d) = %v, want ErrDimension", shape[0], shape[1], err)
		}
	}

	ls, err := linalg.NewLeastSquares(3, 2)
	if err != nil {
		t.Fatal(err)
	}

	x := make([]float64, 2)
	b := []float64{1, 2, 3}
	a := []float64{1, 0, 0, 1, 1, 1}

	if err := ls.Solve(x, b); !errors.Is(err, linalg.ErrNotFactored) {
		t.Errorf("Solve() before Factor() = %v, want ErrNotFactored", err)
	}

	if err := ls.Factor(a[:5]); !errors.Is(err, linalg.ErrDimension) {
		t.Errorf("Factor() of a short matrix = %v, want ErrDimension", err)
	}

	if err := ls.Solve(x, b); !errors.Is(err, linalg.ErrNotFactored) {
		t.Errorf("Solve() after a rejected Factor() = %v, want ErrNotFactored", err)
	}

	for _, bad := range []float64{nan, inf, -inf} {
		broken := slices.Clone(a)
		broken[3] = bad

		if err := ls.Factor(broken); !errors.Is(err, linalg.ErrNonFinite) {
			t.Errorf("Factor() with %v = %v, want ErrNonFinite", bad, err)
		}

		if err := ls.Solve(x, b); !errors.Is(err, linalg.ErrNonFinite) {
			t.Errorf("Solve() after Factor() with %v = %v, want ErrNonFinite", bad, err)
		}
	}

	if err := ls.Factor(a); err != nil {
		t.Fatal(err)
	}

	if err := ls.Solve(x[:1], b); !errors.Is(err, linalg.ErrDimension) {
		t.Errorf("Solve() with a short x = %v, want ErrDimension", err)
	}

	if err := ls.Solve(x, b[:2]); !errors.Is(err, linalg.ErrDimension) {
		t.Errorf("Solve() with a short b = %v, want ErrDimension", err)
	}

	for _, bad := range []float64{nan, inf} {
		if err := ls.Solve(x, []float64{1, bad, 3}); !errors.Is(err, linalg.ErrNonFinite) {
			t.Errorf("Solve() with %v in b = %v, want ErrNonFinite", bad, err)
		}
	}

	if _, err := linalg.SolveLeastSquares(a, 3, 2, b[:2]); !errors.Is(err, linalg.ErrDimension) {
		t.Errorf("SolveLeastSquares() with a short b = %v, want ErrDimension", err)
	}

	cls, err := linalg.NewLeastSquaresComplex(3, 2)
	if err != nil {
		t.Fatal(err)
	}

	cx := make([]complex128, 2)
	cb := []complex128{1, 2, 3}
	ca := []complex128{1, 0, 0, 1, 1, 1}

	if err := cls.Solve(cx, cb); !errors.Is(err, linalg.ErrNotFactored) {
		t.Errorf("complex Solve() before Factor() = %v, want ErrNotFactored", err)
	}

	if err := cls.Factor(ca[:5]); !errors.Is(err, linalg.ErrDimension) {
		t.Errorf("complex Factor() of a short matrix = %v, want ErrDimension", err)
	}

	for _, bad := range []complex128{complex(nan, 0), complex(0, nan), complex(inf, 0), complex(0, -inf)} {
		broken := slices.Clone(ca)
		broken[4] = bad

		if err := cls.Factor(broken); !errors.Is(err, linalg.ErrNonFinite) {
			t.Errorf("complex Factor() with %v = %v, want ErrNonFinite", bad, err)
		}
	}

	if err := cls.Factor(ca); err != nil {
		t.Fatal(err)
	}

	if err := cls.Solve(cx[:1], cb); !errors.Is(err, linalg.ErrDimension) {
		t.Errorf("complex Solve() with a short x = %v, want ErrDimension", err)
	}

	if err := cls.Solve(cx, cb[:2]); !errors.Is(err, linalg.ErrDimension) {
		t.Errorf("complex Solve() with a short b = %v, want ErrDimension", err)
	}

	if err := cls.Solve(cx, []complex128{1, complex(0, nan), 3}); !errors.Is(err, linalg.ErrNonFinite) {
		t.Errorf("complex Solve() with NaN in b = %v, want ErrNonFinite", err)
	}
}

// TestLeastSquaresSurvivesExtremeMagnitudes checks that entries whose squares
// overflow or underflow are neither reported as non-finite nor as dependent.
func TestLeastSquaresSurvivesExtremeMagnitudes(t *testing.T) {
	const (
		rows = 8
		cols = 3
	)

	for _, scale := range []float64{1e200, 1e-200} {
		rng := newRand(123)
		a := randomReal(rng, rows, cols)
		want := []float64{1, -2, 0.5}
		b := mulReal(a, rows, cols, want)

		for i := range a {
			a[i] *= scale
		}

		x, err := linalg.SolveLeastSquares(a, rows, cols, b)
		if err != nil {
			t.Fatalf("scale %g: SolveLeastSquares() = %v", scale, err)
		}

		for j := range cols {
			if math.Abs(x[j]*scale-want[j]) > 1e-10 {
				t.Errorf("scale %g: x[%d]·scale = %v, want %v", scale, j, x[j]*scale, want[j])
			}
		}
	}
}

// TestLeastSquaresHandlesSubnormalColumns uses entries so small that their
// reciprocal overflows, which the norm and the scaling must work around.
func TestLeastSquaresHandlesSubnormalColumns(t *testing.T) {
	const tiny = 1e-310

	x, err := linalg.SolveLeastSquares([]float64{tiny, tiny, 2 * tiny}, 3, 1, []float64{tiny, tiny, 2 * tiny})
	if err != nil {
		t.Fatalf("SolveLeastSquares() = %v", err)
	}

	if math.Abs(x[0]-1) > 1e-10 {
		t.Errorf("x = %v, want 1", x[0])
	}

	a := []complex128{complex(tiny, 0), complex(0, tiny), complex(tiny, tiny)}
	b := []complex128{complex(0, tiny), complex(-tiny, 0), complex(-tiny, tiny)}

	cx, err := linalg.SolveLeastSquaresComplex(a, 3, 1, b)
	if err != nil {
		t.Fatalf("SolveLeastSquaresComplex() = %v", err)
	}

	if cmplx.Abs(cx[0]-complex(0, 1)) > 1e-10 {
		t.Errorf("x = %v, want i", cx[0])
	}
}

func TestLeastSquaresDoesNotAllocate(t *testing.T) {
	const (
		rows = 48
		cols = 10
	)

	rng := newRand(41)
	a := randomReal(rng, rows, cols)
	b := randomReal(rng, rows, 1)
	x := make([]float64, cols)

	ls, err := linalg.NewLeastSquares(rows, cols)
	if err != nil {
		t.Fatal(err)
	}

	allocs := testing.AllocsPerRun(20, func() {
		if ls.Factor(a) != nil || ls.Solve(x, b) != nil {
			t.Fatal("unexpected error")
		}
	})
	if allocs != 0 {
		t.Errorf("real Factor and Solve allocate %v times, want 0", allocs)
	}

	ca := randomComplex(rng, rows, cols)
	cb := randomComplex(rng, rows, 1)
	cx := make([]complex128, cols)

	cls, err := linalg.NewLeastSquaresComplex(rows, cols)
	if err != nil {
		t.Fatal(err)
	}

	allocs = testing.AllocsPerRun(20, func() {
		if cls.Factor(ca) != nil || cls.Solve(cx, cb) != nil {
			t.Fatal("unexpected error")
		}
	})
	if allocs != 0 {
		t.Errorf("complex Factor and Solve allocate %v times, want 0", allocs)
	}
}
