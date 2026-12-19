package linalg

import (
	"fmt"
	"math"
)

// CholeskyComplex factors the Hermitian positive-definite n×n matrix a as
// A = L·Lᴴ, with L lower triangular and a real, positive diagonal.
//
// a is row-major, a[i*n+j] being the entry in row i and column j, and has
// length n*n. Only the lower triangle (j ≤ i) is read, and of the diagonal
// only the real part: a Hermitian matrix has a real diagonal, so an imaginary
// part there is rounding noise. The lower triangle is overwritten by L; the
// strict upper triangle is neither read nor written.
//
// CholeskyComplex does not allocate. It returns [ErrDimension] if n < 1 or
// len(a) != n*n, [ErrNotPositiveDefinite] if a pivot is not positive beyond
// rounding, and [ErrNonFinite] if a pivot is NaN or infinite, which is what a
// NaN or an infinity anywhere in the part that is read leads to. After an
// error the lower triangle of a is partly overwritten and must not be used.
//
// The pivot test is that of [Cholesky]: a pivot is rejected when it is zero,
// negative or at most max(n, 16)·ε of its diagonal entry. As there, it catches
// most but not all matrices that are singular to rounding.
//
// No diagonal loading is applied; see [AddDiagonalComplex].
func CholeskyComplex(a []complex128, n int) error {
	if !holds(len(a), n, n) {
		return fmt.Errorf("%w: CholeskyComplex of %d values as a %d×%d matrix", ErrDimension, len(a), n, n)
	}

	tolerance := pivotTolerance(n)

	for i := range n {
		row := a[i*n : i*n+i+1]

		for j := range i {
			other := a[j*n : j*n+j+1]

			re, im := dotConjugate(row[:j], other[:j])
			scale := 1 / real(other[j])
			row[j] = complex((real(row[j])-re)*scale, (imag(row[j])-im)*scale)
		}

		squares, _ := dotConjugate(row[:i], row[:i])
		diagonal := real(row[i])
		pivot := diagonal - squares

		if math.IsNaN(pivot) || math.IsInf(pivot, 0) {
			return fmt.Errorf("%w: CholeskyComplex pivot %d is %v", ErrNonFinite, i, pivot)
		}

		if pivot <= 0 || pivot <= tolerance*diagonal {
			return fmt.Errorf("%w: pivot %d is %g, of a diagonal entry of %g", ErrNotPositiveDefinite, i, pivot, diagonal)
		}

		row[i] = complex(math.Sqrt(pivot), 0)
	}

	return nil
}

// CholeskySolveComplex solves A·X = B for nrhs right-hand sides, given the
// factor L that [CholeskyComplex] left in the lower triangle of l.
//
// l is the n×n row-major factor; only its lower triangle is read, and of its
// diagonal only the real part. b is the n×nrhs row-major matrix B,
// b[i*nrhs+c] being row i of right-hand side c, and is overwritten by X. For
// a single right-hand side nrhs is 1 and b is the plain vector.
//
// CholeskySolveComplex does not allocate. It returns [ErrDimension] if n < 1,
// nrhs < 1, len(l) != n*n or len(b) != n*nrhs, and [ErrNonFinite] if the
// solution holds a NaN or an infinity, which is what a non-finite entry of b
// leads to; b is then overwritten by that unusable solution. A factor that did
// not come from a successful [CholeskyComplex] gives an undefined result.
func CholeskySolveComplex(l []complex128, n int, b []complex128, nrhs int) error {
	if !holds(len(l), n, n) || !holds(len(b), n, nrhs) {
		return fmt.Errorf("%w: CholeskySolveComplex with a %d-value factor for n=%d and %d values for %d right-hand sides",
			ErrDimension, len(l), n, len(b), nrhs)
	}

	// Forward substitution with L: row i of B loses L[i][k] times row k.
	for i := range n {
		row := l[i*n : i*n+i+1]
		target := b[i*nrhs : (i+1)*nrhs]

		for k, v := range row[:i] {
			vr, vi := real(v), imag(v)
			source := b[k*nrhs : (k+1)*nrhs]

			for c, s := range source {
				sr, si := real(s), imag(s)
				target[c] -= complex(vr*sr-vi*si, vr*si+vi*sr)
			}
		}

		scale := 1 / real(row[i])
		for c, t := range target {
			target[c] = complex(real(t)*scale, imag(t)*scale)
		}
	}

	// Back substitution with Lᴴ, read down the columns of L: once row i of X
	// is known, row k above it loses conj(L[i][k]) times that row.
	for i := n - 1; i >= 0; i-- {
		row := l[i*n : i*n+i+1]
		source := b[i*nrhs : (i+1)*nrhs]

		scale := 1 / real(row[i])
		for c, s := range source {
			source[c] = complex(real(s)*scale, imag(s)*scale)
		}

		for k, v := range row[:i] {
			vr, vi := real(v), -imag(v)
			target := b[k*nrhs : (k+1)*nrhs]

			for c, s := range source {
				sr, si := real(s), imag(s)
				target[c] -= complex(vr*sr-vi*si, vr*si+vi*sr)
			}
		}
	}

	for _, v := range b {
		if !isFiniteComplex(v) {
			return fmt.Errorf("%w: the solution of CholeskySolveComplex", ErrNonFinite)
		}
	}

	return nil
}

// AddDiagonalComplex adds the real value load to every diagonal entry of the
// n×n row-major matrix a, in place. It is the explicit form of Tikhonov
// regularisation (diagonal loading, ridge): A + load·I is positive definite
// whenever A is positive semi-definite and load > 0. Nothing in this package
// applies it for the caller.
//
// AddDiagonalComplex does not allocate. It returns [ErrDimension] if n < 1 or
// len(a) != n*n and [ErrNonFinite] if load is NaN or infinite; a is then
// unchanged.
func AddDiagonalComplex(a []complex128, n int, load float64) error {
	if !holds(len(a), n, n) {
		return fmt.Errorf("%w: AddDiagonalComplex of %d values as a %d×%d matrix", ErrDimension, len(a), n, n)
	}

	if math.IsNaN(load) || math.IsInf(load, 0) {
		return fmt.Errorf("%w: diagonal load %v", ErrNonFinite, load)
	}

	for i := range n {
		a[i*n+i] += complex(load, 0)
	}

	return nil
}

// isFiniteComplex reports whether neither part of v is NaN or infinite.
func isFiniteComplex(v complex128) bool {
	return !math.IsNaN(real(v)) && !math.IsInf(real(v), 0) && !math.IsNaN(imag(v)) && !math.IsInf(imag(v), 0)
}

// dotConjugate returns the real and imaginary part of Σ a[k]·conj(b[k]) over
// the length of a; b must be at least as long.
//
// It is written in real arithmetic, because a complex128 product also guards
// against overflow, which costs more than the multiplication, and it keeps the
// sum in two independent parts for the reason given at [dot].
func dotConjugate(a, b []complex128) (re, im float64) {
	b = b[:len(a)]

	var re0, im0, re1, im1 float64

	k := 0
	for ; k+2 <= len(a); k += 2 {
		ar, ai := real(a[k]), imag(a[k])
		br, bi := real(b[k]), imag(b[k])
		re0 += ar*br + ai*bi
		im0 += ai*br - ar*bi

		ar, ai = real(a[k+1]), imag(a[k+1])
		br, bi = real(b[k+1]), imag(b[k+1])
		re1 += ar*br + ai*bi
		im1 += ai*br - ar*bi
	}

	if k < len(a) {
		ar, ai := real(a[k]), imag(a[k])
		br, bi := real(b[k]), imag(b[k])
		re0 += ar*br + ai*bi
		im0 += ai*br - ar*bi
	}

	return re0 + re1, im0 + im1
}
