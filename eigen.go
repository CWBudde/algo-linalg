package linalg

import (
	"fmt"
	"math"
	"math/cmplx"
)

// eigenMaxSweeps bounds the Jacobi iteration. Random Hermitian matrices of 3
// to 128 rows need 3 to 9 sweeps. A matrix with heavily repeated eigenvalues
// in a general basis needs more, because the cyclic method then converges
// only linearly until its last sweep: up to 23 sweeps at 128 rows with two or
// three distinct eigenvalues. The bound is a guard against a runaway, not a
// working limit.
const eigenMaxSweeps = 64

// EigenHermitian computes all eigenvalues and eigenvectors of the Hermitian
// n×n matrix a by the cyclic Jacobi method.
//
// a is row-major with length n*n. Only the lower triangle (j ≤ i) is read,
// and of the diagonal only the real part. a serves as working storage and is
// destroyed. a and vectors must not overlap.
//
// values has length n and receives the eigenvalues in ascending order; they
// are real. vectors has length n*n and receives the eigenvectors as rows:
// vectors[k*n : (k+1)*n] is the unit-norm eigenvector that belongs to
// values[k], so that A·v = values[k]·v. (As a matrix, vectors is the transpose
// of the usual V whose columns are the eigenvectors, A = V·diag(values)·Vᴴ.)
// The eigenvectors are orthonormal, also within the subspace of a repeated
// eigenvalue, where the choice of basis is not unique.
//
// The eigenvalues are accurate relative to the Frobenius norm of the matrix,
// not each relative to itself: an off-diagonal entry at or below ε/n times
// that norm, with ε = 2⁻⁵², is set to zero and not rotated away.
//
// EigenHermitian does not allocate. Its cost is O(n³) per sweep, which suits
// the small and medium matrices of covariance and subspace methods; it is not
// the method for n in the thousands. A random matrix takes 3 to 9 sweeps. A
// matrix with heavily repeated eigenvalues in a general basis takes two to
// three times as many.
//
// It returns [ErrDimension] if n < 1 or a slice has the wrong length,
// [ErrNonFinite] if the part of a that is read holds a NaN or an infinity or
// if an eigenvalue is above the largest float64, and [ErrNoConvergence] if a
// sweep still rotates after 64 sweeps, which is not known to happen. values
// and vectors are unspecified after an error.
func EigenHermitian(a []complex128, n int, values []float64, vectors []complex128) error {
	if !holds(len(a), n, n) || len(values) != n || len(vectors) != n*n {
		return fmt.Errorf("%w: EigenHermitian with n=%d, %d matrix values, %d eigenvalues and %d eigenvector values",
			ErrDimension, n, len(a), len(values), len(vectors))
	}

	// Make the working matrix exactly Hermitian from its lower triangle, and
	// find the magnitude that every threshold below is relative to.
	largest := 0.0

	for i := range n {
		a[i*n+i] = complex(real(a[i*n+i]), 0)

		for j := range i + 1 {
			entry := a[i*n+j]
			if !isFiniteComplex(entry) {
				return fmt.Errorf("%w: entry (%d,%d) of the matrix", ErrNonFinite, i, j)
			}

			a[j*n+i] = cmplx.Conj(entry)
			largest = max(largest, math.Abs(real(entry)), math.Abs(imag(entry)))
		}
	}

	clear(vectors)

	for i := range n {
		vectors[i*n+i] = 1
	}

	if largest == 0 {
		clear(values)

		return nil
	}

	// Scale by a power of two, which is exact, so that the largest part lies
	// in [1, 2). Squares then neither overflow nor underflow, and an entry
	// that is subnormal after the scaling is far below every threshold.
	exponent := math.Ilogb(largest)
	if exponent != 0 {
		for i, entry := range a {
			a[i] = complex(math.Ldexp(real(entry), -exponent), math.Ldexp(imag(entry), -exponent))
		}
	}

	if _, err := jacobiSweeps(a, n, vectors); err != nil {
		return err
	}

	for i := range n {
		values[i] = math.Ldexp(real(a[i*n+i]), exponent)
		if math.IsInf(values[i], 0) {
			return fmt.Errorf("%w: an eigenvalue of the matrix is above the largest float64", ErrNonFinite)
		}
	}

	sortEigenpairs(values, vectors, n)

	return nil
}

// jacobiSweeps rotates the Hermitian matrix a to diagonal form and accumulates
// the rotations in vectors, whose rows become the eigenvectors. It returns the
// number of sweeps that rotated. The entries of a must be of order one, as
// EigenHermitian scales them.
func jacobiSweeps(a []complex128, n int, vectors []complex128) (int, error) {
	// The Frobenius norm is invariant under the rotations and is computed
	// once.
	total := 0.0

	for _, entry := range a {
		total += real(entry)*real(entry) + imag(entry)*imag(entry)
	}

	// An off-diagonal entry at or below the threshold is set to zero instead
	// of being rotated away. All n(n−1)/2 of them together are below ε times
	// the norm of the matrix, which is the accuracy of the rotations
	// themselves.
	threshold := machineEpsilon * math.Sqrt(total) / float64(n)

	for sweep := range eigenMaxSweeps {
		rotations := 0

		for p := range n - 1 {
			for q := p + 1; q < n; q++ {
				if jacobiRotate(a, n, vectors, p, q, threshold) {
					rotations++
				}
			}
		}

		if rotations == 0 {
			return sweep, nil
		}
	}

	return eigenMaxSweeps, fmt.Errorf("%w: Jacobi eigenvalue iteration after %d sweeps", ErrNoConvergence, eigenMaxSweeps)
}

// jacobiRotate annihilates a[p][q] and a[q][p] with one unitary similarity,
// A ← Vᴴ·A·V, and accumulates V into the eigenvector rows.
//
// With a[p][q] = m·e^{iφ}, V differs from the identity in four entries:
//
//	V[p][p] = c    V[p][q] = s
//	V[q][p] = −s·e^{−iφ}    V[q][q] = c·e^{−iφ}
//
// The phase turns the 2×2 block into a real symmetric one, to which the
// rotation of Golub & Van Loan (2013, section 8.5) applies: t = s/c is the smaller
// root of t² + 2τt − 1 = 0 with τ = (a[q][q] − a[p][p])/(2m).
func jacobiRotate(a []complex128, n int, vectors []complex128, p, q int, threshold float64) bool {
	entry := a[p*n+q]

	magnitude := cmplx.Abs(entry)
	if magnitude <= threshold {
		a[p*n+q], a[q*n+p] = 0, 0

		return false
	}

	tau := (real(a[q*n+q]) - real(a[p*n+p])) / (2 * magnitude)

	// The form that does not cancel. For a huge |τ| it yields t = 0 and the
	// rotation degenerates to the phase alone, which is correct: the entry is
	// then negligible against the difference of the diagonal.
	tangent := 1 / (math.Abs(tau) + math.Sqrt(1+tau*tau))
	if tau < 0 {
		tangent = -tangent
	}

	cosine := 1 / math.Sqrt(1+tangent*tangent)
	sine := tangent * cosine

	// e^{iφ} and the two products with it that the updates need.
	phaseRe, phaseIm := real(entry)/magnitude, imag(entry)/magnitude
	sinePhase := complex(sine*phaseRe, sine*phaseIm)
	cosinePhase := complex(cosine*phaseRe, cosine*phaseIm)

	rowP := a[p*n : (p+1)*n]
	rowQ := a[q*n : (q+1)*n]

	// Rows p and q of Vᴴ·A, for the columns outside the 2×2 block, and their
	// mirror images in columns p and q, which keep the matrix Hermitian
	// without computing A·V separately.
	for k := range n {
		if k == p || k == q {
			continue
		}

		upper, lower := rowP[k], rowQ[k]

		newP := scaleComplex(cosine, upper) - sinePhase*lower
		newQ := scaleComplex(sine, upper) + cosinePhase*lower

		rowP[k], rowQ[k] = newP, newQ
		a[k*n+p], a[k*n+q] = cmplx.Conj(newP), cmplx.Conj(newQ)
	}

	// The 2×2 block in closed form. Assigning the zeros, not computing them,
	// keeps the convergence test exact.
	shift := tangent * magnitude

	rowP[p] = complex(real(rowP[p])-shift, 0)
	rowQ[q] = complex(real(rowQ[q])+shift, 0)
	rowP[q], rowQ[p] = 0, 0

	// Columns p and q of the accumulated V are rows p and q of vectors:
	// V ← V·V_rotation.
	sineConj := cmplx.Conj(sinePhase)
	cosineConj := cmplx.Conj(cosinePhase)

	vectorP := vectors[p*n : (p+1)*n]
	vectorQ := vectors[q*n : (q+1)*n]

	for k, left := range vectorP {
		right := vectorQ[k]

		vectorP[k] = scaleComplex(cosine, left) - sineConj*right
		vectorQ[k] = scaleComplex(sine, left) + cosineConj*right
	}

	return true
}

// scaleComplex returns factor·value for a real factor.
func scaleComplex(factor float64, value complex128) complex128 {
	return complex(factor*real(value), factor*imag(value))
}

// sortEigenpairs orders values ascending by insertion and carries the rows of
// vectors along. Insertion is stable and needs no storage; n is small.
func sortEigenpairs(values []float64, vectors []complex128, n int) {
	for i := 1; i < n; i++ {
		for j := i; j > 0 && values[j] < values[j-1]; j-- {
			values[j], values[j-1] = values[j-1], values[j]

			upper := vectors[(j-1)*n : j*n]
			lower := vectors[j*n : (j+1)*n]

			for k := range upper {
				upper[k], lower[k] = lower[k], upper[k]
			}
		}
	}
}
