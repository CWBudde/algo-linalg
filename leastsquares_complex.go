package linalg

import (
	"fmt"
	"math"
	"math/cmplx"
)

// LeastSquaresComplex solves over-determined and square complex linear systems
// in the least-squares sense, min ‖A·x − b‖₂, by Householder QR with column
// pivoting. It is the complex counterpart of [LeastSquares]: a workspace for
// one shape whose [LeastSquaresComplex.Factor] and [LeastSquaresComplex.Solve]
// do not allocate.
//
// A LeastSquaresComplex is not safe for concurrent use.
type LeastSquaresComplex struct {
	rows, cols int
	rank       int
	state      error
	rankErrors []rankError

	// qr holds the factorisation of the column-scaled matrix, column by
	// column: qr[j*rows+i] is row i of column j. R is on and above the
	// diagonal, the Householder vectors (with an implied leading 1) are below
	// it. scale[j] is the norm that the column now at position j was divided
	// by, perm[j] its index in the caller's matrix.
	qr    []complex128
	tau   []float64
	perm  []int
	scale []float64
	norms []float64
	exact []float64
	work  []complex128
}

// NewLeastSquaresComplex returns a workspace for rows×cols matrices. It
// allocates; nothing else on the workspace does.
//
// It returns [ErrDimension] unless 1 ≤ cols ≤ rows: an under-determined system
// has no unique least-squares solution, and this package does not pick the
// minimum-norm one.
func NewLeastSquaresComplex(rows, cols int) (*LeastSquaresComplex, error) {
	if cols < 1 || rows < cols || rows > math.MaxInt/cols {
		return nil, fmt.Errorf("%w: least squares needs 1 ≤ cols ≤ rows, got %d×%d", ErrDimension, rows, cols)
	}

	return &LeastSquaresComplex{
		rows:       rows,
		cols:       cols,
		state:      ErrNotFactored,
		rankErrors: newRankErrors(cols),
		qr:         make([]complex128, rows*cols),
		tau:        make([]float64, cols),
		perm:       make([]int, cols),
		scale:      make([]float64, cols),
		norms:      make([]float64, cols),
		exact:      make([]float64, cols),
		work:       make([]complex128, rows),
	}, nil
}

// Rows returns the number of rows the workspace was built for.
func (s *LeastSquaresComplex) Rows() int { return s.rows }

// Cols returns the number of columns the workspace was built for.
func (s *LeastSquaresComplex) Cols() int { return s.cols }

// Rank returns the numerical rank found by the last
// [LeastSquaresComplex.Factor]: the number of columns if it succeeded, the
// number of independent columns found before it stopped if it returned
// [ErrRankDeficient], and 0 otherwise.
func (s *LeastSquaresComplex) Rank() int { return s.rank }

// Factor computes the factorisation A·P = Q·R of the rows×cols row-major
// matrix a (a[i*cols+j] is row i, column j; length rows*cols). a is copied and
// not modified. Factor does not allocate, except for the value of an
// [ErrDimension] or [ErrNonFinite]; a rejected rank costs nothing.
//
// Rank deficiency is an error, not a regularised answer. The rule is that of
// [LeastSquares.Factor]: every column of A is divided by its Euclidean norm,
// and Factor returns [ErrRankDeficient] as soon as the pivot column has
//
//	|R[k][k]| ≤ max(rows, 16) · ε,   ε = 2⁻⁵².
//
// Factor returns [ErrDimension] if len(a) != rows*cols, leaving an earlier
// factorisation in place, and [ErrNonFinite] if a holds a NaN or an infinity
// or a column whose Euclidean norm is above the largest float64.
// After [ErrRankDeficient] or [ErrNonFinite] the workspace holds no
// factorisation and [LeastSquaresComplex.Solve] returns the same error.
func (s *LeastSquaresComplex) Factor(a []complex128) error {
	rows, cols := s.rows, s.cols

	if !holds(len(a), rows, cols) {
		return fmt.Errorf("%w: Factor of %d values as a %d×%d matrix", ErrDimension, len(a), rows, cols)
	}

	s.rank = 0

	for j := range cols {
		column := s.qr[j*rows : (j+1)*rows]
		for i := range column {
			column[i] = a[i*cols+j]
		}

		norm := norm2Complex(column)
		if math.IsNaN(norm) || math.IsInf(norm, 0) {
			s.state = fmt.Errorf("%w: column %d of the least-squares matrix", ErrNonFinite, j)

			return s.state
		}

		// Every column is brought to unit norm, which makes the rank decision
		// independent of the units of the unknowns. A zero column stays zero
		// and is found by the pivoting.
		s.perm[j] = j
		s.scale[j] = 1
		s.norms[j] = 0
		s.exact[j] = 0

		if norm > 0 {
			scaleColumnComplex(column, norm)

			s.scale[j] = norm
			s.norms[j] = 1
			s.exact[j] = 1
		}
	}

	threshold := pivotTolerance(rows)

	for k := range cols {
		s.pivot(k)

		column := s.qr[k*rows+k : (k+1)*rows]

		// The running estimate chose the pivot; the decision about the rank
		// uses the norm as it really is.
		norm := norm2Complex(column)

		if norm <= threshold {
			s.state = &s.rankErrors[k]

			return s.state
		}

		s.tau[k] = householderComplex(column, norm)
		s.rank = k + 1

		s.reflectTrailingColumns(k)
	}

	s.state = nil

	return nil
}

// pivot moves the column with the largest remaining norm into position k.
func (s *LeastSquaresComplex) pivot(k int) {
	best := k

	for j := k + 1; j < s.cols; j++ {
		if s.norms[j] > s.norms[best] {
			best = j
		}
	}

	if best == k {
		return
	}

	rows := s.rows
	first := s.qr[k*rows : (k+1)*rows]
	second := s.qr[best*rows : (best+1)*rows]

	for i := range first {
		first[i], second[i] = second[i], first[i]
	}

	s.perm[k], s.perm[best] = s.perm[best], s.perm[k]
	s.scale[k], s.scale[best] = s.scale[best], s.scale[k]
	s.norms[k], s.norms[best] = s.norms[best], s.norms[k]
	s.exact[k], s.exact[best] = s.exact[best], s.exact[k]
}

// reflectTrailingColumns applies the Householder reflector of step k to the
// columns right of it and brings their remaining norms up to date.
func (s *LeastSquaresComplex) reflectTrailingColumns(k int) {
	rows := s.rows
	tau := s.tau[k]
	vector := s.qr[k*rows+k+1 : (k+1)*rows]

	for j := k + 1; j < s.cols; j++ {
		column := s.qr[j*rows+k : (j+1)*rows]

		head := reflectComplex(vector, tau, column)

		s.norms[j] = remainingNorm(s.norms[j], s.exact[j], head)
		if s.norms[j] < 0 {
			s.norms[j] = norm2Complex(column[1:])
			s.exact[j] = s.norms[j]
		}
	}
}

// Solve computes the x that minimises ‖A·x − b‖₂ for the matrix of the last
// successful [LeastSquaresComplex.Factor]. x has length cols and is
// overwritten; b has length rows and is not modified. Solve does not allocate,
// except for the value of an [ErrDimension].
//
// It returns [ErrNotFactored] before the first Factor, the error of the last
// Factor if that one failed, [ErrDimension] on a length mismatch and
// [ErrNonFinite] if the solution holds a NaN or an infinity, which is what a
// non-finite entry of b leads to. x is unspecified after an error.
func (s *LeastSquaresComplex) Solve(x, b []complex128) error {
	if s.state != nil {
		return s.state
	}

	rows, cols := s.rows, s.cols

	if len(x) != cols || len(b) != rows {
		return fmt.Errorf("%w: Solve with %d unknowns and %d equations on a %d×%d workspace",
			ErrDimension, len(x), len(b), rows, cols)
	}

	work := s.work
	copy(work, b)

	grow := 1.0

	if maxAbsComplex(work) > largeRightHandSide {
		for i, v := range work {
			work[i] = complex(real(v)/rightHandSideScale, imag(v)/rightHandSideScale)
		}

		grow = rightHandSideScale
	}

	// Qᴴ·b, one reflector after the other.
	for k := range cols {
		reflectComplex(s.qr[k*rows+k+1:(k+1)*rows], s.tau[k], work[k:])
	}

	// R·z = (Qᴴ·b)[:cols], eliminating one unknown at a time from the rows
	// above it, which walks down a column of R.
	for j := cols - 1; j >= 0; j-- {
		column := s.qr[j*rows : j*rows+j+1]

		value := work[j] / column[j]

		unscaled := complex(real(value)/s.scale[j]*grow, imag(value)/s.scale[j]*grow)
		if !isFiniteComplex(unscaled) {
			return errSolution
		}

		x[s.perm[j]] = unscaled

		vr, vi := real(value), imag(value)

		for i, r := range column[:j] {
			rr, ri := real(r), imag(r)
			work[i] -= complex(rr*vr-ri*vi, rr*vi+ri*vr)
		}
	}

	return nil
}

// SolveLeastSquaresComplex returns the x that minimises ‖A·x − b‖₂ for the
// rows×cols row-major matrix a and the right-hand side b of length rows.
// Neither is modified. It allocates a [LeastSquaresComplex] workspace and the
// result on every call; use the workspace directly in a loop.
//
// The errors are those of [NewLeastSquaresComplex],
// [LeastSquaresComplex.Factor] and [LeastSquaresComplex.Solve]:
// [ErrDimension], [ErrRankDeficient] and [ErrNonFinite].
func SolveLeastSquaresComplex(a []complex128, rows, cols int, b []complex128) ([]complex128, error) {
	s, err := NewLeastSquaresComplex(rows, cols)
	if err != nil {
		return nil, err
	}

	if len(b) != rows {
		return nil, fmt.Errorf("%w: %d equations for %d rows", ErrDimension, len(b), rows)
	}

	if err := s.Factor(a); err != nil {
		return nil, err
	}

	x := make([]complex128, cols)
	if err := s.Solve(x, b); err != nil {
		return nil, err
	}

	return x, nil
}

// householderComplex turns x, whose Euclidean norm is norm > 0, into the
// Householder vector that maps it onto a multiple of the first unit vector,
// and returns the factor tau of the reflector H = I − tau·v·vᴴ. tau is real,
// so H is Hermitian as well as unitary.
//
// On return x[0] holds the image, −e^{iθ}·norm with θ the argument of the
// old x[0], which is the diagonal entry of R, and x[1:] holds v[1:]; v[0] is
// 1 and not stored. The phase is the one that avoids cancellation (Golub &
// Van Loan 2013, section 5.1).
func householderComplex(x []complex128, norm float64) float64 {
	head := x[0]
	magnitude := cmplx.Abs(head)

	image := complex(-norm, 0)

	if magnitude > 0 {
		// The phase comes first: norm/magnitude overflows for a tiny head. A
		// subnormal head is scaled up for it, because its magnitude has too
		// few bits to divide by.
		phase := head
		if magnitude < 0x1p-1000 {
			phase = complex(real(head)*0x1p200, imag(head)*0x1p200)
		}

		length := cmplx.Abs(phase)
		image = complex(-norm*(real(phase)/length), -norm*(imag(phase)/length))
	}

	// v = x − image·e₁, scaled so that its first entry is 1. |head − image| is
	// |head| + norm, the largest entry of v, so the scaling cannot overflow.
	scale := 1 / (head - image)
	sr, si := real(scale), imag(scale)

	for i := 1; i < len(x); i++ {
		xr, xi := real(x[i]), imag(x[i])
		x[i] = complex(xr*sr-xi*si, xr*si+xi*sr)
	}

	x[0] = image

	return (magnitude + norm) / norm
}

// reflectComplex applies H = I − tau·v·vᴴ to target in place, where v has an
// implied leading 1 followed by vector, and len(target) = len(vector)+1. It
// returns the magnitude of the new leading entry.
func reflectComplex(vector []complex128, tau float64, target []complex128) float64 {
	tail := target[1:]

	// tau·vᴴ·target
	re, im := dotConjugate(tail[:len(vector)], vector)
	re = tau * (re + real(target[0]))
	im = tau * (im + imag(target[0]))

	target[0] -= complex(re, im)

	for i, v := range vector {
		vr, vi := real(v), imag(v)
		tail[i] -= complex(re*vr-im*vi, re*vi+im*vr)
	}

	return cmplx.Abs(target[0])
}

// maxAbsComplex returns the largest magnitude of a real or imaginary part in x,
// NaN if x holds one.
func maxAbsComplex(x []complex128) float64 {
	largest := 0.0

	for _, v := range x {
		largest = max(largest, math.Abs(real(v)), math.Abs(imag(v)))
	}

	return largest
}

// norm2Complex returns the Euclidean norm of x. The parts are scaled by the
// largest magnitude first, so that neither an overflow nor an underflow of
// the squares distorts the result. A NaN or an infinity in x gives NaN or
// +Inf.
func norm2Complex(x []complex128) float64 {
	largest := maxAbsComplex(x)

	if largest == 0 || math.IsNaN(largest) || math.IsInf(largest, 0) {
		return largest
	}

	scale := 1 / largest
	if math.IsInf(scale, 0) {
		// largest is subnormal and its reciprocal overflows.
		scale = 0x1p1000
		largest = 0x1p-1000
	}

	sum := 0.0

	for _, v := range x {
		re, im := real(v)*scale, imag(v)*scale
		sum += re*re + im*im
	}

	return largest * math.Sqrt(sum)
}

// scaleColumnComplex divides x by norm > 0.
func scaleColumnComplex(x []complex128, norm float64) {
	// A subnormal norm has no finite reciprocal; dividing is slower but exact
	// in the same way.
	inverse := 1 / norm
	if math.IsInf(inverse, 0) {
		for i, v := range x {
			x[i] = complex(real(v)/norm, imag(v)/norm)
		}

		return
	}

	for i, v := range x {
		x[i] = complex(real(v)*inverse, imag(v)*inverse)
	}
}
