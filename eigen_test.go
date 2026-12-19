package linalg_test

import (
	"errors"
	"math"
	"math/cmplx"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/cwbudde/algo-linalg"
)

// checkEigen verifies the four defining properties of a Hermitian
// eigendecomposition and returns the largest residual and the largest
// departure from orthonormality, both relative to the size of the matrix.
func checkEigen(t *testing.T, a []complex128, n int, values []float64, vectors []complex128) (residual, orthogonality float64) {
	t.Helper()

	scale := 0.0
	for _, v := range a {
		scale = max(scale, cmplx.Abs(v))
	}

	if scale == 0 {
		scale = 1
	}

	for k := 1; k < n; k++ {
		if values[k] < values[k-1] {
			t.Errorf("eigenvalues are not ascending: %v", values)

			break
		}
	}

	for k := range n {
		vector := vectors[k*n : (k+1)*n]
		applied := mulComplex(a, n, n, vector)

		for i := range n {
			applied[i] -= complex(values[k], 0) * vector[i]
		}

		residual = max(residual, normComplex(applied)/scale)

		for other := range n {
			var product complex128
			for i := range n {
				product += cmplx.Conj(vectors[other*n+i]) * vector[i]
			}

			if other == k {
				product--
			}

			orthogonality = max(orthogonality, cmplx.Abs(product))
		}
	}

	return residual, orthogonality
}

func TestEigenHermitianSatisfiesItsDefinition(t *testing.T) {
	var worstResidual, worstOrthogonality worst

	for _, n := range []int{1, 2, 3, 5, 16, 40} {
		for seed := range uint64(3) {
			rng := newRand(300*uint64(n) + seed)
			a := randomHermitian(rng, n)

			values := make([]float64, n)
			vectors := make([]complex128, n*n)

			if err := linalg.EigenHermitian(slices.Clone(a), n, values, vectors); err != nil {
				t.Fatalf("n=%d seed=%d: EigenHermitian() = %v", n, seed, err)
			}

			residual, orthogonality := checkEigen(t, a, n, values, vectors)
			if residual > 1e-13 {
				t.Errorf("n=%d seed=%d: ‖Av−λv‖/max|A| = %.3g, want < 1e-13", n, seed, residual)
			}

			if orthogonality > 1e-13 {
				t.Errorf("n=%d seed=%d: |vᵢᴴvⱼ−δᵢⱼ| = %.3g, want < 1e-13", n, seed, orthogonality)
			}

			// The trace is the sum of the eigenvalues.
			trace, sum := 0.0, 0.0
			for i := range n {
				trace += real(a[i*n+i])
				sum += values[i]
			}

			if math.Abs(trace-sum) > 1e-12*float64(n) {
				t.Errorf("n=%d seed=%d: eigenvalues sum to %v, the trace is %v", n, seed, sum, trace)
			}

			worstResidual.add(residual)
			worstOrthogonality.add(orthogonality)
		}
	}

	worstResidual.report(t, "‖Av−λv‖/max|A|")
	worstOrthogonality.report(t, "|vᵢᴴvⱼ−δᵢⱼ|")
}

// TestEigenHermitianKnownSpectra uses matrices whose eigenvalues are known in
// closed form.
func TestEigenHermitianKnownSpectra(t *testing.T) {
	cases := []struct {
		name string
		a    []complex128
		n    int
		want []float64
	}{
		{"1x1", []complex128{-3.5}, 1, []float64{-3.5}},
		{"2x2 diagonal", []complex128{5, 0, 0, -1}, 2, []float64{-1, 5}},
		{"2x2 imaginary coupling", []complex128{2, complex(0, 1), complex(0, -1), 2}, 2, []float64{1, 3}},
		{"2x2 real symmetric", []complex128{2, 1, 1, 2}, 2, []float64{1, 3}},
		{"2x2 equal", []complex128{4, 0, 0, 4}, 2, []float64{4, 4}},
		{"3x3 identity", []complex128{1, 0, 0, 0, 1, 0, 0, 0, 1}, 3, []float64{1, 1, 1}},
		{"3x3 zero", make([]complex128, 9), 3, []float64{0, 0, 0}},
		// The 3×3 matrix of ones has eigenvalues 0, 0, 3.
		{"3x3 ones", []complex128{1, 1, 1, 1, 1, 1, 1, 1, 1}, 3, []float64{0, 0, 3}},
	}

	for _, tc := range cases {
		values := make([]float64, tc.n)
		vectors := make([]complex128, tc.n*tc.n)

		if err := linalg.EigenHermitian(slices.Clone(tc.a), tc.n, values, vectors); err != nil {
			t.Fatalf("%s: EigenHermitian() = %v", tc.name, err)
		}

		for k, want := range tc.want {
			if math.Abs(values[k]-want) > 1e-14 {
				t.Errorf("%s: eigenvalue %d = %v, want %v", tc.name, k, values[k], want)
			}
		}

		residual, orthogonality := checkEigen(t, tc.a, tc.n, values, vectors)
		if residual > 1e-14 || orthogonality > 1e-14 {
			t.Errorf("%s: residual %.3g, orthogonality %.3g", tc.name, residual, orthogonality)
		}
	}
}

// TestEigenHermitianRepeatedEigenvalues builds U·D·Uᴴ with a unitary
// Householder reflector U and a diagonal D that holds 1 three times and 4
// twice. A repeated eigenvalue leaves the eigenvectors free within their
// subspace; they must still be orthonormal.
func TestEigenHermitianRepeatedEigenvalues(t *testing.T) {
	const n = 5

	spectrum := []float64{1, 1, 1, 4, 4}

	rng := newRand(55)
	u := randomComplex(rng, n, 1)
	norm := normComplex(u)

	reflector := make([]complex128, n*n)

	for i := range n {
		for j := range n {
			reflector[i*n+j] = -2 * u[i] * cmplx.Conj(u[j]) / complex(norm*norm, 0)
		}

		reflector[i*n+i]++
	}

	a := make([]complex128, n*n)

	for i := range n {
		for j := range n {
			var sum complex128
			for k := range n {
				sum += reflector[i*n+k] * complex(spectrum[k], 0) * cmplx.Conj(reflector[j*n+k])
			}

			a[i*n+j] = sum
		}
	}

	values := make([]float64, n)
	vectors := make([]complex128, n*n)

	if err := linalg.EigenHermitian(slices.Clone(a), n, values, vectors); err != nil {
		t.Fatalf("EigenHermitian() = %v", err)
	}

	for k, want := range spectrum {
		if math.Abs(values[k]-want) > 1e-13 {
			t.Errorf("eigenvalue %d = %v, want %v", k, values[k], want)
		}
	}

	residual, orthogonality := checkEigen(t, a, n, values, vectors)
	if residual > 1e-13 || orthogonality > 1e-13 {
		t.Errorf("residual %.3g, orthogonality %.3g, want both < 1e-13", residual, orthogonality)
	}
}

// TestEigenHermitianReadsOnlyTheLowerTriangle fills the strict upper triangle
// with NaN and adds an imaginary part to the diagonal: neither may matter.
func TestEigenHermitianReadsOnlyTheLowerTriangle(t *testing.T) {
	const n = 6

	rng := newRand(66)
	a := randomHermitian(rng, n)

	want := make([]float64, n)
	wantVectors := make([]complex128, n*n)

	if err := linalg.EigenHermitian(slices.Clone(a), n, want, wantVectors); err != nil {
		t.Fatal(err)
	}

	lower := slices.Clone(a)

	for i := range n {
		lower[i*n+i] += complex(0, 2)

		for j := i + 1; j < n; j++ {
			lower[i*n+j] = cmplx.NaN()
		}
	}

	values := make([]float64, n)
	vectors := make([]complex128, n*n)

	if err := linalg.EigenHermitian(lower, n, values, vectors); err != nil {
		t.Fatalf("EigenHermitian() with NaN above the diagonal = %v", err)
	}

	if !slices.Equal(values, want) || !slices.Equal(vectors, wantVectors) {
		t.Error("the upper triangle or the imaginary part of the diagonal changed the result")
	}
}

// TestEigenHermitianIsScaleInvariant checks entries whose squares overflow or
// underflow: the relative accuracy must not depend on the magnitude.
func TestEigenHermitianIsScaleInvariant(t *testing.T) {
	const n = 4

	rng := newRand(88)
	base := randomHermitian(rng, n)

	want := make([]float64, n)
	vectors := make([]complex128, n*n)

	if err := linalg.EigenHermitian(slices.Clone(base), n, want, vectors); err != nil {
		t.Fatal(err)
	}

	for _, scale := range []float64{1e200, 1e-200} {
		a := slices.Clone(base)
		for i := range a {
			a[i] *= complex(scale, 0)
		}

		values := make([]float64, n)

		if err := linalg.EigenHermitian(a, n, values, vectors); err != nil {
			t.Fatalf("scale %g: EigenHermitian() = %v", scale, err)
		}

		for k := range n {
			values[k] /= scale

			if math.Abs(values[k]-want[k]) > 1e-13 {
				t.Errorf("scale %g: eigenvalue %d = %v·scale, want %v·scale", scale, k, values[k], want[k])
			}
		}

		// The eigenvectors do not depend on the scale, so they are checked
		// against the unscaled matrix, where the helper cannot overflow.
		residual, orthogonality := checkEigen(t, base, n, values, vectors)
		if residual > 1e-13 || orthogonality > 1e-13 {
			t.Errorf("scale %g: residual %.3g, orthogonality %.3g", scale, residual, orthogonality)
		}
	}
}

// TestEigenHermitianHandlesSubnormalEntries uses entries so small that their
// reciprocal overflows.
func TestEigenHermitianHandlesSubnormalEntries(t *testing.T) {
	const tiny = 1e-310

	a := []complex128{0, 0, complex(0, tiny), 0}
	values := make([]float64, 2)
	vectors := make([]complex128, 4)

	if err := linalg.EigenHermitian(a, 2, values, vectors); err != nil {
		t.Fatalf("EigenHermitian() = %v", err)
	}

	if math.Abs(values[0]/tiny+1) > 1e-10 || math.Abs(values[1]/tiny-1) > 1e-10 {
		t.Errorf("eigenvalues %v, want ∓%v", values, tiny)
	}

	for k := range 2 {
		norm := normComplex(vectors[k*2 : k*2+2])
		if math.Abs(norm-1) > 1e-14 {
			t.Errorf("eigenvector %d has norm %v", k, norm)
		}
	}
}

func TestEigenHermitianRejectsBadInput(t *testing.T) {
	nan, inf := math.NaN(), math.Inf(1)
	values := make([]float64, 2)
	vectors := make([]complex128, 4)
	good := []complex128{1, 0, 0, 2}

	dimension := map[string]error{
		"n=0":           linalg.EigenHermitian(nil, 0, nil, nil),
		"n<0":           linalg.EigenHermitian(good, -2, values, vectors),
		"short matrix":  linalg.EigenHermitian(good[:3], 2, values, vectors),
		"short values":  linalg.EigenHermitian(slices.Clone(good), 2, values[:1], vectors),
		"short vectors": linalg.EigenHermitian(slices.Clone(good), 2, values, vectors[:3]),
	}

	for name, err := range dimension {
		if !errors.Is(err, linalg.ErrDimension) {
			t.Errorf("%s: EigenHermitian() = %v, want ErrDimension", name, err)
		}
	}

	nonFinite := map[string][]complex128{
		"NaN diagonal":      {complex(nan, 0), 0, 0, 2},
		"NaN off-diagonal":  {1, 0, complex(0, nan), 2},
		"Inf diagonal":      {1, 0, 0, complex(inf, 0)},
		"-Inf off-diagonal": {1, 0, complex(-inf, 0), 2},
	}

	for name, a := range nonFinite {
		if err := linalg.EigenHermitian(a, 2, values, vectors); !errors.Is(err, linalg.ErrNonFinite) {
			t.Errorf("%s: EigenHermitian() = %v, want ErrNonFinite", name, err)
		}
	}
}

func TestEigenHermitianDoesNotAllocate(t *testing.T) {
	const n = 12

	rng := newRand(99)
	a := randomHermitian(rng, n)
	work := make([]complex128, n*n)
	values := make([]float64, n)
	vectors := make([]complex128, n*n)

	allocs := testing.AllocsPerRun(20, func() {
		copy(work, a)

		if linalg.EigenHermitian(work, n, values, vectors) != nil {
			t.Fatal("unexpected error")
		}
	})
	if allocs != 0 {
		t.Errorf("EigenHermitian allocates %v times, want 0", allocs)
	}
}

// randomUnitaryRows returns n orthonormal complex rows of length n, by
// Gram–Schmidt with one re-orthogonalisation.
func randomUnitaryRows(rng *rand.Rand, n int) []complex128 {
	q := make([]complex128, n*n)

	for k := range n {
		row := q[k*n : (k+1)*n]
		for i := range row {
			row[i] = complex(rng.NormFloat64(), rng.NormFloat64())
		}

		for range 2 {
			for other := range k {
				basis := q[other*n : (other+1)*n]

				var product complex128
				for i := range row {
					product += cmplx.Conj(basis[i]) * row[i]
				}

				for i := range row {
					row[i] -= product * basis[i]
				}
			}
		}

		norm := complex(normComplex(row), 0)
		for i := range row {
			row[i] /= norm
		}
	}

	return q
}

// clusteredHermitian returns Σ dₖ·qₖqₖᴴ with a random unitary basis and the
// spectrum dₖ = 1 + k mod clusters, so that every eigenvalue is repeated
// about n/clusters times.
func clusteredHermitian(rng *rand.Rand, n, clusters int) (a []complex128, spectrum []float64) {
	q := randomUnitaryRows(rng, n)
	a = make([]complex128, n*n)
	spectrum = make([]float64, n)

	for k := range n {
		spectrum[k] = float64(1 + k%clusters)
	}

	for i := range n {
		for j := range i + 1 {
			var sum complex128
			for k := range n {
				sum += q[k*n+i] * complex(spectrum[k], 0) * cmplx.Conj(q[k*n+j])
			}

			a[i*n+j] = sum
			a[j*n+i] = cmplx.Conj(sum)
		}
	}

	slices.Sort(spectrum)

	return a, spectrum
}

// TestEigenHermitianClusteredEigenvalues uses matrices with two or three
// distinct eigenvalues, each repeated many times, in a random complex basis.
// Inside a cluster the rotation angles are decided by rounding noise; the
// result must still be a decomposition, and the method must still converge.
func TestEigenHermitianClusteredEigenvalues(t *testing.T) {
	var worstResidual, worstOrthogonality, worstValue worst

	for _, clusters := range []int{2, 3} {
		for _, n := range []int{24, 32, 64, 96} {
			for seed := range uint64(4) {
				rng := newRand(7000*uint64(clusters) + 10*uint64(n) + seed)
				a, spectrum := clusteredHermitian(rng, n, clusters)

				values := make([]float64, n)
				vectors := make([]complex128, n*n)

				if err := linalg.EigenHermitian(slices.Clone(a), n, values, vectors); err != nil {
					t.Fatalf("%d clusters, n=%d, seed=%d: EigenHermitian() = %v", clusters, n, seed, err)
				}

				residual, orthogonality := checkEigen(t, a, n, values, vectors)
				if residual > 1e-12 || orthogonality > 1e-12 {
					t.Errorf("%d clusters, n=%d, seed=%d: residual %.3g, orthogonality %.3g, want both < 1e-12",
						clusters, n, seed, residual, orthogonality)
				}

				for k, want := range spectrum {
					deviation := math.Abs(values[k] - want)
					worstValue.add(deviation)

					if deviation > 1e-12 {
						t.Errorf("%d clusters, n=%d, seed=%d: eigenvalue %d = %v, want %v", clusters, n, seed, k, values[k], want)

						break
					}
				}

				worstResidual.add(residual)
				worstOrthogonality.add(orthogonality)
			}
		}
	}

	worstResidual.report(t, "‖Av−λv‖/max|A|")
	worstOrthogonality.report(t, "|vᵢᴴvⱼ−δᵢⱼ|")
	worstValue.report(t, "|λ−λ_true|")
}

// TestEigenHermitianNegligibleComplexEntry has one off-diagonal entry in the
// subnormal range next to entries of order one. Its phase cannot be formed by
// a division there; the entry must be dropped, not rotated.
func TestEigenHermitianNegligibleComplexEntry(t *testing.T) {
	want := []float64{1, 2.5 - math.Sqrt(0.5), 2.5 + math.Sqrt(0.5)}

	for _, entry := range []complex128{
		0,
		complex(5e-324, 5e-324),
		complex(1e-323, 5e-324),
		complex(3e-322, -1e-322),
		complex(1e-310, 2e-310),
		complex(1e-300, 1e-300),
	} {
		// The lower triangle of [[1, c̄, 0], [c, 2, 0.5], [0, 0.5, 3]].
		a := []complex128{
			1, 0, 0,
			entry, 2, 0,
			0, 0.5, 3,
		}
		values := make([]float64, 3)
		vectors := make([]complex128, 9)

		if err := linalg.EigenHermitian(a, 3, values, vectors); err != nil {
			t.Fatalf("entry %v: EigenHermitian() = %v", entry, err)
		}

		for k := range 3 {
			if math.Abs(values[k]-want[k]) > 1e-14 {
				t.Errorf("entry %v: eigenvalue %d = %v, want %v", entry, k, values[k], want[k])
			}

			if norm := normComplex(vectors[k*3 : k*3+3]); math.Abs(norm-1) > 1e-14 {
				t.Errorf("entry %v: eigenvector %d has norm %v", entry, k, norm)
			}
		}
	}
}

// TestEigenHermitianNearTheLargestFloat checks the two ends of the range: a
// matrix whose eigenvalues are representable is solved, and one whose largest
// eigenvalue is not reports that instead of returning an infinity.
func TestEigenHermitianNearTheLargestFloat(t *testing.T) {
	const huge = 1e307

	values := make([]float64, 2)
	vectors := make([]complex128, 4)

	// Eigenvalues 1e307 and 3e307.
	a := []complex128{complex(2*huge, 0), 0, complex(0, huge), complex(2*huge, 0)}
	if err := linalg.EigenHermitian(a, 2, values, vectors); err != nil {
		t.Fatalf("EigenHermitian() = %v", err)
	}

	if math.Abs(values[0]/huge-1) > 1e-14 || math.Abs(values[1]/huge-3) > 1e-14 {
		t.Errorf("eigenvalues %v, want %v and %v", values, huge, 3*huge)
	}

	// Eigenvalues 0 and 3e308, which is above the largest float64.
	a = []complex128{complex(15*huge, 0), 0, complex(15*huge, 0), complex(15*huge, 0)}
	if err := linalg.EigenHermitian(a, 2, values, vectors); !errors.Is(err, linalg.ErrNonFinite) {
		t.Errorf("EigenHermitian() = %v with eigenvalues %v, want ErrNonFinite", err, values)
	}
}

// jacobiSweepCount returns the number of rotating sweeps for the Hermitian
// matrix a, whose entries are of order one.
func jacobiSweepCount(t *testing.T, a []complex128, n int) int {
	t.Helper()

	vectors := make([]complex128, n*n)
	for i := range n {
		vectors[i*n+i] = 1
	}

	sweeps, err := linalg.JacobiSweeps(slices.Clone(a), n, vectors)
	if err != nil {
		t.Fatalf("n=%d: %v", n, err)
	}

	return sweeps
}

// TestEigenHermitianSweepCounts pins the sweep counts that the documentation
// states: 3 to 9 for random matrices, and up to 23 for matrices with heavily
// repeated eigenvalues in a random basis, where the cyclic method converges
// only linearly until its last sweep. The bounds leave a margin for other
// platforms.
func TestEigenHermitianSweepCounts(t *testing.T) {
	for _, n := range []int{3, 8, 16, 32, 64, 128} {
		low, high := math.MaxInt, 0

		for seed := range uint64(5) {
			a := randomHermitian(newRand(900*uint64(n)+seed), n)
			sweeps := jacobiSweepCount(t, a, n)
			low, high = min(low, sweeps), max(high, sweeps)
		}

		t.Logf("random, n=%d: %d to %d sweeps", n, low, high)

		if high > 10 {
			t.Errorf("random, n=%d: %d sweeps, want at most 10", n, high)
		}
	}

	for _, clusters := range []int{2, 3} {
		for _, n := range []int{16, 32, 64, 128} {
			low, high := math.MaxInt, 0

			for seed := range uint64(5) {
				a, _ := clusteredHermitian(newRand(1700*uint64(n)+uint64(clusters)+10*seed), n, clusters)
				sweeps := jacobiSweepCount(t, a, n)
				low, high = min(low, sweeps), max(high, sweeps)
			}

			t.Logf("%d clusters, n=%d: %d to %d sweeps", clusters, n, low, high)

			if high > 26 {
				t.Errorf("%d clusters, n=%d: %d sweeps, want at most 26", clusters, n, high)
			}
		}
	}
}
