package linalg

import (
	"fmt"
	"math"
)

// machineEpsilon is the spacing of float64 at 1.
const machineEpsilon = 0x1p-52

// pivotFloor is the smallest multiple of ε that a pivot is compared with. The
// tolerances grow with the size of the matrix, but the rounding of a
// factorisation of two or three rows already leaves several ε.
const pivotFloor = 16

// pivotTolerance returns the relative size at or below which a pivot of a
// matrix with n rows is rounding noise: max(n, 16)·ε.
func pivotTolerance(n int) float64 {
	return float64(max(n, pivotFloor)) * machineEpsilon
}

// holds reports whether a slice of the given length is a rows×cols matrix. It
// does not form rows*cols, which wraps around for absurd dimensions.
func holds(length, rows, cols int) bool {
	return rows >= 1 && cols >= 1 && length%rows == 0 && length/rows == cols
}

// normRefresh decides when the running estimate of a column norm is computed
// afresh during pivoting. The estimate is reduced by one entry per step; once
// it has fallen to this fraction of the last exactly computed norm, half of
// its digits are cancellation error.
const normRefresh = 1e-4

// A right-hand side with an entry above largeRightHandSide is divided by
// rightHandSideScale for the solve, and the solution multiplied by it. The
// reflectors and the back substitution form intermediate values that are
// larger than b and than the solution, and would overflow near the largest
// float64. The factor is a power of two, so the scaling does not round, except
// for entries some 570 decimal orders of magnitude below the largest.
const (
	largeRightHandSide = 0x1p960
	rightHandSideScale = 0x1p64
)

// LeastSquares solves over-determined and square linear systems in the
// least-squares sense, min ‖A·x − b‖₂, by Householder QR with column pivoting.
// It is a workspace for one shape: [LeastSquares.Factor] and
// [LeastSquares.Solve] reuse its buffers and do not allocate, so one value
// serves a loop over many matrices of the same size.
//
// A LeastSquares is not safe for concurrent use.
type LeastSquares struct {
	rows, cols int
	rank       int
	state      error
	rankErrors []rankError

	// qr holds the factorisation of the column-scaled matrix, column by
	// column: qr[j*rows+i] is row i of column j. R is on and above the
	// diagonal, the Householder vectors (with an implied leading 1) are below
	// it. scale[j] is the norm that the column now at position j was divided
	// by, perm[j] its index in the caller's matrix.
	qr    []float64
	tau   []float64
	perm  []int
	scale []float64
	norms []float64
	exact []float64
	work  []float64
}

// NewLeastSquares returns a workspace for rows×cols matrices. It allocates;
// nothing else on the workspace does.
//
// It returns [ErrDimension] unless 1 ≤ cols ≤ rows: an under-determined system
// has no unique least-squares solution, and this package does not pick the
// minimum-norm one.
func NewLeastSquares(rows, cols int) (*LeastSquares, error) {
	if cols < 1 || rows < cols || rows > math.MaxInt/cols {
		return nil, fmt.Errorf("%w: least squares needs 1 ≤ cols ≤ rows, got %d×%d", ErrDimension, rows, cols)
	}

	return &LeastSquares{
		rows:       rows,
		cols:       cols,
		state:      ErrNotFactored,
		rankErrors: newRankErrors(cols),
		qr:         make([]float64, rows*cols),
		tau:        make([]float64, cols),
		perm:       make([]int, cols),
		scale:      make([]float64, cols),
		norms:      make([]float64, cols),
		exact:      make([]float64, cols),
		work:       make([]float64, rows),
	}, nil
}

// Rows returns the number of rows the workspace was built for.
func (s *LeastSquares) Rows() int { return s.rows }

// Cols returns the number of columns the workspace was built for.
func (s *LeastSquares) Cols() int { return s.cols }

// Rank returns the numerical rank found by the last [LeastSquares.Factor]: the
// number of columns if it succeeded, the number of independent columns found
// before it stopped if it returned [ErrRankDeficient], and 0 otherwise.
func (s *LeastSquares) Rank() int { return s.rank }

// Factor computes the factorisation A·P = Q·R of the rows×cols row-major
// matrix a (a[i*cols+j] is row i, column j; length rows*cols). a is copied and
// not modified. Factor does not allocate, except for the value of an
// [ErrDimension] or [ErrNonFinite]; a rejected rank costs nothing.
//
// Rank deficiency is an error, not a regularised answer. Factor first divides
// every column of A by its Euclidean norm, so the decision does not depend on
// the units of the unknowns, and then returns [ErrRankDeficient] as soon as
// the pivot column has
//
//	|R[k][k]| ≤ max(rows, 16) · ε,   ε = 2⁻⁵²,
//
// that is, as soon as the part of a column that is orthogonal to the columns
// chosen before it is at most that fraction of the column itself. That covers
// a zero column, an exactly dependent column and a column that is dependent
// to rounding. A matrix that is merely ill-conditioned passes, and its
// solution is as accurate as its condition number allows. The tolerance grows
// with the number of rows, as the rounding error of the factorisation does,
// so the condition number at which a matrix is rejected falls with it:
// roughly 3e14 up to 16 rows and 5e10 at 100 000 rows.
//
// Factor returns [ErrDimension] if len(a) != rows*cols, leaving an earlier
// factorisation in place, and [ErrNonFinite] if a holds a NaN or an infinity
// or a column whose Euclidean norm is above the largest float64.
// After [ErrRankDeficient] or [ErrNonFinite] the workspace holds no
// factorisation and [LeastSquares.Solve] returns the same error.
func (s *LeastSquares) Factor(a []float64) error {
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

		norm := norm2(column)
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
			scaleColumn(column, norm)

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
		norm := norm2(column)

		if norm <= threshold {
			s.state = &s.rankErrors[k]

			return s.state
		}

		s.tau[k] = householder(column, norm)
		s.rank = k + 1

		s.reflectTrailingColumns(k)
	}

	s.state = nil

	return nil
}

// pivot moves the column with the largest remaining norm into position k.
func (s *LeastSquares) pivot(k int) {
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
func (s *LeastSquares) reflectTrailingColumns(k int) {
	rows := s.rows
	tau := s.tau[k]
	vector := s.qr[k*rows+k+1 : (k+1)*rows]

	for j := k + 1; j < s.cols; j++ {
		column := s.qr[j*rows+k : (j+1)*rows]
		tail := column[1:]

		sum := tau * (column[0] + dot(vector, tail))
		column[0] -= sum

		for i, v := range vector {
			tail[i] -= sum * v
		}

		s.norms[j] = remainingNorm(s.norms[j], s.exact[j], math.Abs(column[0]))
		if s.norms[j] < 0 {
			s.norms[j] = norm2(tail)
			s.exact[j] = s.norms[j]
		}
	}
}

// Solve computes the x that minimises ‖A·x − b‖₂ for the matrix of the last
// successful [LeastSquares.Factor]. x has length cols and is overwritten; b
// has length rows and is not modified. Solve does not allocate, except for the
// value of an [ErrDimension].
//
// It returns [ErrNotFactored] before the first Factor, the error of the last
// Factor if that one failed, [ErrDimension] on a length mismatch and
// [ErrNonFinite] if the solution holds a NaN or an infinity, which is what a
// non-finite entry of b leads to. x is unspecified after an error.
func (s *LeastSquares) Solve(x, b []float64) error {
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

	if maxAbs(work) > largeRightHandSide {
		for i := range work {
			work[i] *= 1 / rightHandSideScale
		}

		grow = rightHandSideScale
	}

	// Qᴴ·b, one reflector after the other.
	for k := range cols {
		vector := s.qr[k*rows+k+1 : (k+1)*rows]
		tail := work[k+1:]

		sum := s.tau[k] * (work[k] + dot(vector, tail))
		work[k] -= sum

		for i, v := range vector {
			tail[i] -= sum * v
		}
	}

	// R·z = (Qᴴ·b)[:cols], eliminating one unknown at a time from the rows
	// above it, which walks down a column of R.
	for j := cols - 1; j >= 0; j-- {
		column := s.qr[j*rows : j*rows+j+1]

		value := work[j] / column[j]

		unscaled := value / s.scale[j] * grow
		if math.IsNaN(unscaled) || math.IsInf(unscaled, 0) {
			return errSolution
		}

		x[s.perm[j]] = unscaled

		for i, v := range column[:j] {
			work[i] -= v * value
		}
	}

	return nil
}

// SolveLeastSquares returns the x that minimises ‖A·x − b‖₂ for the rows×cols
// row-major matrix a and the right-hand side b of length rows. Neither is
// modified. It allocates a [LeastSquares] workspace and the result on every
// call; use the workspace directly in a loop.
//
// The errors are those of [NewLeastSquares], [LeastSquares.Factor] and
// [LeastSquares.Solve]: [ErrDimension], [ErrRankDeficient] and [ErrNonFinite].
func SolveLeastSquares(a []float64, rows, cols int, b []float64) ([]float64, error) {
	s, err := NewLeastSquares(rows, cols)
	if err != nil {
		return nil, err
	}

	if len(b) != rows {
		return nil, fmt.Errorf("%w: %d equations for %d rows", ErrDimension, len(b), rows)
	}

	if err := s.Factor(a); err != nil {
		return nil, err
	}

	x := make([]float64, cols)
	if err := s.Solve(x, b); err != nil {
		return nil, err
	}

	return x, nil
}

// householder turns x, whose Euclidean norm is norm > 0, into the Householder
// vector that maps it onto a multiple of the first unit vector, and returns
// the factor tau of the reflector H = I − tau·v·vᵀ.
//
// On return x[0] holds the image, −sign(x[0])·norm, which is the diagonal
// entry of R, and x[1:] holds v[1:]; v[0] is 1 and not stored. The sign is
// the one that avoids cancellation (Golub & Van Loan 2013, section 5.1).
func householder(x []float64, norm float64) float64 {
	head := x[0]

	image := -norm
	if head < 0 {
		image = norm
	}

	// v = x − image·e₁, scaled so that its first entry is 1. |head − image| is
	// |head| + norm, the largest entry of v, so the scaling cannot overflow.
	scale := 1 / (head - image)
	for i := 1; i < len(x); i++ {
		x[i] *= scale
	}

	x[0] = image

	return (math.Abs(head) + norm) / norm
}

// remainingNorm brings the norm of a column up to date after its leading
// entry, of magnitude removed, has left the part that is still to be
// factored: √(norm² − removed²), computed without squaring norm.
//
// exact is the norm at the last exact computation. When the result has
// dropped to [normRefresh] of it, cancellation has eaten too many digits and
// the function returns −1 to ask for a fresh computation.
func remainingNorm(norm, exact, removed float64) float64 {
	if norm == 0 {
		return 0
	}

	ratio := removed / norm

	rest := (1 - ratio) * (1 + ratio)
	if rest <= 0 {
		return -1
	}

	norm *= math.Sqrt(rest)
	if norm <= normRefresh*exact {
		return -1
	}

	return norm
}

// maxAbs returns the largest magnitude in x, NaN if x holds one.
func maxAbs(x []float64) float64 {
	largest := 0.0

	for _, v := range x {
		largest = max(largest, math.Abs(v))
	}

	return largest
}

// norm2 returns the Euclidean norm of x. The entries are scaled by the
// largest magnitude first, so that neither an overflow nor an underflow of
// the squares distorts the result. A NaN or an infinity in x gives NaN or
// +Inf.
func norm2(x []float64) float64 {
	largest := maxAbs(x)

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
		scaled := v * scale
		sum += scaled * scaled
	}

	return largest * math.Sqrt(sum)
}

// scaleColumn divides x by norm > 0.
func scaleColumn(x []float64, norm float64) {
	// A subnormal norm has no finite reciprocal; dividing is slower but exact
	// in the same way.
	inverse := 1 / norm
	if math.IsInf(inverse, 0) {
		for i := range x {
			x[i] /= norm
		}

		return
	}

	for i := range x {
		x[i] *= inverse
	}
}
