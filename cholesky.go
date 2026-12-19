package linalg

import (
	"fmt"
	"math"
)

// Cholesky factors the symmetric positive-definite n×n matrix a as A = L·Lᵀ,
// with L lower triangular and a positive diagonal.
//
// a is row-major, a[i*n+j] being the entry in row i and column j, and has
// length n*n. Only the lower triangle (j ≤ i) is read. It is overwritten by L;
// the strict upper triangle is neither read nor written, so it may hold
// anything.
//
// Cholesky does not allocate. It returns [ErrDimension] if n < 1 or
// len(a) != n*n, [ErrNotPositiveDefinite] if a pivot is not positive beyond
// rounding, and [ErrNonFinite] if a pivot is NaN or infinite, which is what a
// NaN or an infinity anywhere in the lower triangle leads to. After an error
// the lower triangle of a is partly overwritten and must not be used.
//
// The pivot of row i is what is left of a[i][i] after the rows before it. It
// is rejected when it is zero, negative or at most max(n, 16)·ε of a[i][i],
// with ε = 2⁻⁵²: a remainder that small is rounding error. This catches most
// matrices that are singular to rounding, but not all: without pivoting the
// noise in a pivot can exceed that bound when the rows before it are
// ill-conditioned, and the factor is then meaningless although no error is
// returned. In the package tests 0.5 % of the singular Gram matrices MᵀM
// with 3 to 8 columns pass. Where a matrix can be rank deficient, load its
// diagonal first.
//
// No diagonal loading is applied; see [AddDiagonal].
func Cholesky(a []float64, n int) error {
	if !holds(len(a), n, n) {
		return fmt.Errorf("%w: Cholesky of %d values as a %d×%d matrix", ErrDimension, len(a), n, n)
	}

	tolerance := pivotTolerance(n)

	for i := range n {
		row := a[i*n : i*n+i+1]

		for j := range i {
			other := a[j*n : j*n+j+1]

			row[j] = (row[j] - dot(row[:j], other[:j])) / other[j]
		}

		diagonal := row[i]
		pivot := diagonal - dot(row[:i], row[:i])

		if math.IsNaN(pivot) || math.IsInf(pivot, 0) {
			return fmt.Errorf("%w: Cholesky pivot %d is %v", ErrNonFinite, i, pivot)
		}

		if pivot <= 0 || pivot <= tolerance*diagonal {
			return fmt.Errorf("%w: pivot %d is %g, of a diagonal entry of %g", ErrNotPositiveDefinite, i, pivot, diagonal)
		}

		row[i] = math.Sqrt(pivot)
	}

	return nil
}

// CholeskySolve solves A·X = B for nrhs right-hand sides, given the factor L
// that [Cholesky] left in the lower triangle of l.
//
// l is the n×n row-major factor; only its lower triangle is read. b is the
// n×nrhs row-major matrix B, b[i*nrhs+c] being row i of right-hand side c, and
// is overwritten by X. For a single right-hand side nrhs is 1 and b is the
// plain vector.
//
// CholeskySolve does not allocate. It returns [ErrDimension] if n < 1,
// nrhs < 1, len(l) != n*n or len(b) != n*nrhs, and [ErrNonFinite] if the
// solution holds a NaN or an infinity, which is what a non-finite entry of b
// leads to; b is then overwritten by that unusable solution. A factor that did
// not come from a successful [Cholesky] gives an undefined result.
func CholeskySolve(l []float64, n int, b []float64, nrhs int) error {
	if !holds(len(l), n, n) || !holds(len(b), n, nrhs) {
		return fmt.Errorf("%w: CholeskySolve with a %d-value factor for n=%d and %d values for %d right-hand sides",
			ErrDimension, len(l), n, len(b), nrhs)
	}

	if nrhs == 1 {
		choleskySolveVector(l, n, b)
	} else {
		choleskySolveMatrix(l, n, b, nrhs)
	}

	for _, v := range b {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("%w: the solution of CholeskySolve", ErrNonFinite)
		}
	}

	return nil
}

// choleskySolveVector is forward substitution with L followed by back
// substitution with Lᵀ, for one right-hand side.
func choleskySolveVector(l []float64, n int, b []float64) {
	for i := range n {
		row := l[i*n : i*n+i+1]

		b[i] = (b[i] - dot(row[:i], b[:i])) / row[i]
	}

	// Lᵀ is read down the columns of L. Eliminating one solved unknown from
	// all rows above it walks along a row of L, which is contiguous.
	for i := n - 1; i >= 0; i-- {
		row := l[i*n : i*n+i+1]

		value := b[i] / row[i]
		b[i] = value

		for k, v := range row[:i] {
			b[k] -= v * value
		}
	}
}

// choleskySolveMatrix is [choleskySolveVector] for several right-hand sides at
// once: every scalar of the vector form becomes a row of b.
func choleskySolveMatrix(l []float64, n int, b []float64, nrhs int) {
	for i := range n {
		row := l[i*n : i*n+i+1]
		target := b[i*nrhs : (i+1)*nrhs]

		for k, v := range row[:i] {
			source := b[k*nrhs : (k+1)*nrhs]
			for c := range target {
				target[c] -= v * source[c]
			}
		}

		for c := range target {
			target[c] /= row[i]
		}
	}

	for i := n - 1; i >= 0; i-- {
		row := l[i*n : i*n+i+1]
		source := b[i*nrhs : (i+1)*nrhs]

		for c := range source {
			source[c] /= row[i]
		}

		for k, v := range row[:i] {
			target := b[k*nrhs : (k+1)*nrhs]
			for c := range target {
				target[c] -= v * source[c]
			}
		}
	}
}

// AddDiagonal adds load to every diagonal entry of the n×n row-major matrix a,
// in place. It is the explicit form of Tikhonov regularisation (diagonal
// loading, ridge): A + load·I is positive definite whenever A is positive
// semi-definite and load > 0. Nothing in this package applies it for the
// caller.
//
// AddDiagonal does not allocate. It returns [ErrDimension] if n < 1 or
// len(a) != n*n and [ErrNonFinite] if load is NaN or infinite; a is then
// unchanged.
func AddDiagonal(a []float64, n int, load float64) error {
	if !holds(len(a), n, n) {
		return fmt.Errorf("%w: AddDiagonal of %d values as a %d×%d matrix", ErrDimension, len(a), n, n)
	}

	if math.IsNaN(load) || math.IsInf(load, 0) {
		return fmt.Errorf("%w: diagonal load %v", ErrNonFinite, load)
	}

	for i := range n {
		a[i*n+i] += load
	}

	return nil
}

// dot returns Σ a[i]·b[i] over the length of a; b must be at least as long.
//
// The sum is kept in four independent parts. A single running sum makes every
// addition wait for the one before it, and that chain, not the arithmetic, is
// what bounds the speed of a factorisation. The grouping is fixed, so the
// result is as reproducible as that of the plain loop, and no less accurate.
func dot(a, b []float64) float64 {
	b = b[:len(a)]

	var s0, s1, s2, s3 float64

	i := 0
	for ; i+4 <= len(a); i += 4 {
		s0 += a[i] * b[i]
		s1 += a[i+1] * b[i+1]
		s2 += a[i+2] * b[i+2]
		s3 += a[i+3] * b[i+3]
	}

	for ; i < len(a); i++ {
		s0 += a[i] * b[i]
	}

	return (s0 + s1) + (s2 + s3)
}
