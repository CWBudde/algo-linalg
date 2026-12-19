package linalg_test

import (
	"errors"
	"math"
	"math/cmplx"
	"slices"
	"testing"

	"github.com/cwbudde/algo-linalg"
)

var choleskySizes = []int{1, 2, 3, 8, 33, 100}

func TestCholeskySolvesRandomSystems(t *testing.T) {
	var worstResidual, worstFactor worst

	for _, n := range choleskySizes {
		for seed := range uint64(4) {
			rng := newRand(100*uint64(n) + seed)
			a := randomSPD(rng, n)
			b := randomReal(rng, n, 1)

			l := slices.Clone(a)
			if err := linalg.Cholesky(l, n); err != nil {
				t.Fatalf("n=%d seed=%d: Cholesky() = %v", n, seed, err)
			}

			// The factor reproduces A: (L·Lᵀ)[i][j] = Σ_k L[i][k]·L[j][k].
			scale := 0.0
			for _, v := range a {
				scale = max(scale, math.Abs(v))
			}

			for i := range n {
				for j := range i + 1 {
					sum := 0.0
					for k := range j + 1 {
						sum += l[i*n+k] * l[j*n+k]
					}

					worstFactor.add(math.Abs(sum-a[i*n+j]) / scale)
				}
			}

			x := slices.Clone(b)
			if err := linalg.CholeskySolve(l, n, x, 1); err != nil {
				t.Fatalf("n=%d seed=%d: CholeskySolve() = %v", n, seed, err)
			}

			residual := normReal(subReal(mulReal(a, n, n, x), b)) / normReal(b)
			worstResidual.add(residual)

			if residual > 1e-12 {
				t.Errorf("n=%d seed=%d: relative residual %.3g, want < 1e-12", n, seed, residual)
			}
		}
	}

	if worstFactor.value > 1e-13 {
		t.Errorf("factor reproduces A to %.3g of its largest entry, want < 1e-13", worstFactor.value)
	}

	worstResidual.report(t, "relative residual ‖Ax−b‖/‖b‖")
	worstFactor.report(t, "factor error max|LLᵀ−A|/max|A|")
}

func TestCholeskyComplexSolvesRandomSystems(t *testing.T) {
	var worstResidual, worstFactor worst

	for _, n := range choleskySizes {
		for seed := range uint64(4) {
			rng := newRand(7000 + 100*uint64(n) + seed)
			a := randomHPD(rng, n)
			b := randomComplex(rng, n, 1)

			l := slices.Clone(a)
			if err := linalg.CholeskyComplex(l, n); err != nil {
				t.Fatalf("n=%d seed=%d: CholeskyComplex() = %v", n, seed, err)
			}

			scale := 0.0
			for _, v := range a {
				scale = max(scale, cmplx.Abs(v))
			}

			for i := range n {
				if imag(l[i*n+i]) != 0 || real(l[i*n+i]) <= 0 {
					t.Fatalf("n=%d: diagonal of the factor is %v, want real and positive", n, l[i*n+i])
				}

				for j := range i + 1 {
					var sum complex128
					for k := range j + 1 {
						sum += l[i*n+k] * cmplx.Conj(l[j*n+k])
					}

					worstFactor.add(cmplx.Abs(sum-a[i*n+j]) / scale)
				}
			}

			x := slices.Clone(b)
			if err := linalg.CholeskySolveComplex(l, n, x, 1); err != nil {
				t.Fatalf("n=%d seed=%d: CholeskySolveComplex() = %v", n, seed, err)
			}

			residual := normComplex(subComplex(mulComplex(a, n, n, x), b)) / normComplex(b)
			worstResidual.add(residual)

			if residual > 1e-12 {
				t.Errorf("n=%d seed=%d: relative residual %.3g, want < 1e-12", n, seed, residual)
			}
		}
	}

	if worstFactor.value > 1e-13 {
		t.Errorf("factor reproduces A to %.3g of its largest entry, want < 1e-13", worstFactor.value)
	}

	worstResidual.report(t, "relative residual ‖Ax−b‖/‖b‖")
	worstFactor.report(t, "factor error max|LLᴴ−A|/max|A|")
}

// TestCholeskyReadsOnlyTheLowerTriangle fills the strict upper triangle with
// NaN: the factorisation must neither read nor write it.
func TestCholeskyReadsOnlyTheLowerTriangle(t *testing.T) {
	const n = 6

	rng := newRand(11)
	a := randomSPD(rng, n)
	want := slices.Clone(a)

	if err := linalg.Cholesky(want, n); err != nil {
		t.Fatal(err)
	}

	for i := range n {
		for j := i + 1; j < n; j++ {
			a[i*n+j] = math.NaN()
		}
	}

	if err := linalg.Cholesky(a, n); err != nil {
		t.Fatalf("Cholesky() with NaN above the diagonal = %v", err)
	}

	for i := range n {
		for j := range n {
			if j > i {
				if !math.IsNaN(a[i*n+j]) {
					t.Errorf("entry (%d,%d) above the diagonal was written", i, j)
				}

				continue
			}

			if a[i*n+j] != want[i*n+j] {
				t.Errorf("L[%d][%d] = %v, want %v", i, j, a[i*n+j], want[i*n+j])
			}
		}
	}

	h := randomHPD(rng, n)
	wantComplex := slices.Clone(h)

	if err := linalg.CholeskyComplex(wantComplex, n); err != nil {
		t.Fatal(err)
	}

	for i := range n {
		// The imaginary part of the diagonal is ignored.
		h[i*n+i] += complex(0, 3)

		for j := i + 1; j < n; j++ {
			h[i*n+j] = cmplx.NaN()
		}
	}

	if err := linalg.CholeskyComplex(h, n); err != nil {
		t.Fatalf("CholeskyComplex() with NaN above the diagonal = %v", err)
	}

	for i := range n {
		for j := range i + 1 {
			if h[i*n+j] != wantComplex[i*n+j] {
				t.Errorf("L[%d][%d] = %v, want %v", i, j, h[i*n+j], wantComplex[i*n+j])
			}
		}

		for j := i + 1; j < n; j++ {
			if !cmplx.IsNaN(h[i*n+j]) {
				t.Errorf("complex entry (%d,%d) above the diagonal was written", i, j)
			}
		}
	}
}

func TestCholeskySolveSeveralRightHandSides(t *testing.T) {
	const (
		n    = 9
		nrhs = 4
	)

	rng := newRand(21)
	a := randomSPD(rng, n)
	b := randomReal(rng, n, nrhs)

	l := slices.Clone(a)
	if err := linalg.Cholesky(l, n); err != nil {
		t.Fatal(err)
	}

	x := slices.Clone(b)
	if err := linalg.CholeskySolve(l, n, x, nrhs); err != nil {
		t.Fatal(err)
	}

	for c := range nrhs {
		column := make([]float64, n)
		for i := range n {
			column[i] = b[i*nrhs+c]
		}

		if err := linalg.CholeskySolve(l, n, column, 1); err != nil {
			t.Fatal(err)
		}

		for i := range n {
			if math.Abs(x[i*nrhs+c]-column[i]) > 1e-14*math.Abs(column[i]) {
				t.Errorf("column %d row %d: %v, want %v", c, i, x[i*nrhs+c], column[i])
			}
		}
	}

	h := randomHPD(rng, n)
	hb := randomComplex(rng, n, nrhs)

	hl := slices.Clone(h)
	if err := linalg.CholeskyComplex(hl, n); err != nil {
		t.Fatal(err)
	}

	hx := slices.Clone(hb)
	if err := linalg.CholeskySolveComplex(hl, n, hx, nrhs); err != nil {
		t.Fatal(err)
	}

	for c := range nrhs {
		column := make([]complex128, n)
		rhs := make([]complex128, n)

		for i := range n {
			column[i] = hx[i*nrhs+c]
			rhs[i] = hb[i*nrhs+c]
		}

		residual := normComplex(subComplex(mulComplex(h, n, n, column), rhs)) / normComplex(rhs)
		if residual > 1e-12 {
			t.Errorf("complex column %d: relative residual %.3g", c, residual)
		}
	}
}

func TestCholeskyRejectsIndefiniteMatrices(t *testing.T) {
	cases := map[string][]float64{
		"indefinite":        {1, 2, 2, 1},
		"negative diagonal": {-1, 0, 0, 1},
		"zero":              {0, 0, 0, 0},
		"semi-definite":     {1, 1, 1, 1},
	}

	for name, a := range cases {
		if err := linalg.Cholesky(slices.Clone(a), 2); !errors.Is(err, linalg.ErrNotPositiveDefinite) {
			t.Errorf("%s: Cholesky() = %v, want ErrNotPositiveDefinite", name, err)
		}

		c := make([]complex128, len(a))
		for i, v := range a {
			c[i] = complex(v, 0)
		}

		if err := linalg.CholeskyComplex(c, 2); !errors.Is(err, linalg.ErrNotPositiveDefinite) {
			t.Errorf("%s: CholeskyComplex() = %v, want ErrNotPositiveDefinite", name, err)
		}
	}

	// A Hermitian matrix with eigenvalues −1 and 3.
	h := []complex128{1, 0, complex(0, 2), 1}
	if err := linalg.CholeskyComplex(h, 2); !errors.Is(err, linalg.ErrNotPositiveDefinite) {
		t.Errorf("CholeskyComplex() = %v, want ErrNotPositiveDefinite", err)
	}
}

// TestAddDiagonalMakesASemiDefiniteMatrixSolvable is the explicit form of
// Tikhonov regularisation: the load is the caller's decision.
func TestAddDiagonalMakesASemiDefiniteMatrixSolvable(t *testing.T) {
	const n = 4

	// Rank one: u·uᵀ.
	u := []float64{1, 2, -1, 0.5}
	a := make([]float64, n*n)

	for i := range n {
		for j := range n {
			a[i*n+j] = u[i] * u[j]
		}
	}

	if err := linalg.Cholesky(slices.Clone(a), n); !errors.Is(err, linalg.ErrNotPositiveDefinite) {
		t.Fatalf("Cholesky() of a rank-one matrix = %v, want ErrNotPositiveDefinite", err)
	}

	loaded := slices.Clone(a)
	if err := linalg.AddDiagonal(loaded, n, 1e-3); err != nil {
		t.Fatal(err)
	}

	for i := range n {
		if loaded[i*n+i] != a[i*n+i]+1e-3 {
			t.Fatalf("diagonal %d = %v, want %v", i, loaded[i*n+i], a[i*n+i]+1e-3)
		}
	}

	l := slices.Clone(loaded)
	if err := linalg.Cholesky(l, n); err != nil {
		t.Fatalf("Cholesky() after loading = %v", err)
	}

	b := []float64{1, 0, 2, -1}
	x := slices.Clone(b)

	if err := linalg.CholeskySolve(l, n, x, 1); err != nil {
		t.Fatal(err)
	}

	if residual := normReal(subReal(mulReal(loaded, n, n, x), b)) / normReal(b); residual > 1e-10 {
		t.Errorf("relative residual against the loaded matrix %.3g", residual)
	}

	c := make([]complex128, n*n)
	for i, v := range a {
		c[i] = complex(v, 0)
	}

	if err := linalg.AddDiagonalComplex(c, n, 1e-3); err != nil {
		t.Fatal(err)
	}

	if err := linalg.CholeskyComplex(c, n); err != nil {
		t.Errorf("CholeskyComplex() after loading = %v", err)
	}
}

func TestCholeskyRejectsBadInput(t *testing.T) {
	nan, inf := math.NaN(), math.Inf(1)

	dimension := []struct {
		name string
		err  error
	}{
		{"Cholesky n=0", linalg.Cholesky(nil, 0)},
		{"Cholesky n<0", linalg.Cholesky([]float64{1}, -1)},
		{"Cholesky short", linalg.Cholesky([]float64{1, 0, 0}, 2)},
		{"Cholesky long", linalg.Cholesky([]float64{1, 0, 0, 1, 0}, 2)},
		{"CholeskySolve n=0", linalg.CholeskySolve(nil, 0, nil, 1)},
		{"CholeskySolve nrhs=0", linalg.CholeskySolve([]float64{1}, 1, nil, 0)},
		{"CholeskySolve short l", linalg.CholeskySolve([]float64{1, 0, 0}, 2, []float64{1, 1}, 1)},
		{"CholeskySolve short b", linalg.CholeskySolve([]float64{1, 0, 0, 1}, 2, []float64{1}, 1)},
		{"CholeskySolve b/nrhs", linalg.CholeskySolve([]float64{1, 0, 0, 1}, 2, []float64{1, 1}, 2)},
		{"AddDiagonal n=0", linalg.AddDiagonal(nil, 0, 1)},
		{"AddDiagonal short", linalg.AddDiagonal([]float64{1}, 2, 1)},
		{"CholeskyComplex n=0", linalg.CholeskyComplex(nil, 0)},
		{"CholeskyComplex short", linalg.CholeskyComplex([]complex128{1, 0, 0}, 2)},
		{"CholeskySolveComplex n=0", linalg.CholeskySolveComplex(nil, 0, nil, 1)},
		{"CholeskySolveComplex nrhs=0", linalg.CholeskySolveComplex([]complex128{1}, 1, nil, 0)},
		{"CholeskySolveComplex short b", linalg.CholeskySolveComplex([]complex128{1, 0, 0, 1}, 2, []complex128{1}, 1)},
		{"AddDiagonalComplex n=0", linalg.AddDiagonalComplex(nil, 0, 1)},
		{"AddDiagonalComplex short", linalg.AddDiagonalComplex([]complex128{1}, 2, 1)},
	}

	for _, tc := range dimension {
		if !errors.Is(tc.err, linalg.ErrDimension) {
			t.Errorf("%s: got %v, want ErrDimension", tc.name, tc.err)
		}
	}

	nonFinite := []struct {
		name string
		err  error
	}{
		{"Cholesky NaN diagonal", linalg.Cholesky([]float64{nan, 0, 0, 1}, 2)},
		{"Cholesky NaN below", linalg.Cholesky([]float64{1, 0, nan, 1}, 2)},
		{"Cholesky Inf diagonal", linalg.Cholesky([]float64{inf, 0, 0, 1}, 2)},
		{"Cholesky Inf below", linalg.Cholesky([]float64{1, 0, inf, 1}, 2)},
		{"CholeskySolve NaN", linalg.CholeskySolve([]float64{1, 0, 0, 1}, 2, []float64{nan, 1}, 1)},
		{"CholeskySolve Inf", linalg.CholeskySolve([]float64{1, 0, 0, 1}, 2, []float64{1, inf}, 1)},
		{"AddDiagonal NaN", linalg.AddDiagonal([]float64{1}, 1, nan)},
		{"CholeskyComplex NaN", linalg.CholeskyComplex([]complex128{complex(nan, 0), 0, 0, 1}, 2)},
		{"CholeskyComplex NaN below", linalg.CholeskyComplex([]complex128{1, 0, complex(0, nan), 1}, 2)},
		{"CholeskyComplex Inf", linalg.CholeskyComplex([]complex128{1, 0, complex(inf, 0), 1}, 2)},
		{"CholeskySolveComplex NaN", linalg.CholeskySolveComplex([]complex128{1, 0, 0, 1}, 2, []complex128{complex(0, nan), 1}, 1)},
		{"AddDiagonalComplex Inf", linalg.AddDiagonalComplex([]complex128{1}, 1, inf)},
	}

	for _, tc := range nonFinite {
		if !errors.Is(tc.err, linalg.ErrNonFinite) {
			t.Errorf("%s: got %v, want ErrNonFinite", tc.name, tc.err)
		}
	}
}

func TestCholeskyDoesNotAllocate(t *testing.T) {
	const n = 24

	rng := newRand(31)
	a := randomSPD(rng, n)
	b := randomReal(rng, n, 2)
	l := make([]float64, n*n)
	x := make([]float64, 2*n)

	allocs := testing.AllocsPerRun(20, func() {
		copy(l, a)
		copy(x, b)

		if linalg.Cholesky(l, n) != nil || linalg.CholeskySolve(l, n, x, 2) != nil {
			t.Fatal("unexpected error")
		}
	})
	if allocs != 0 {
		t.Errorf("real factor and solve allocate %v times, want 0", allocs)
	}

	h := randomHPD(rng, n)
	hb := randomComplex(rng, n, 2)
	hl := make([]complex128, n*n)
	hx := make([]complex128, 2*n)

	allocs = testing.AllocsPerRun(20, func() {
		copy(hl, h)
		copy(hx, hb)

		if linalg.CholeskyComplex(hl, n) != nil || linalg.CholeskySolveComplex(hl, n, hx, 2) != nil {
			t.Fatal("unexpected error")
		}
	})
	if allocs != 0 {
		t.Errorf("complex factor and solve allocate %v times, want 0", allocs)
	}
}
