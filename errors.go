package linalg

import (
	"errors"
	"fmt"
)

// Sentinel errors. Every error this package returns wraps exactly one of them,
// so callers test with [errors.Is].
var (
	// ErrDimension reports a size that is not positive, a slice whose length
	// does not match the stated dimensions, or a shape the routine does not
	// support (for example more columns than rows in a least-squares problem).
	ErrDimension = errors.New("linalg: dimension mismatch")

	// ErrNotPositiveDefinite reports that a Cholesky factorisation met a pivot
	// that is zero, negative or of the size of rounding. See [Cholesky] for
	// the tolerance.
	ErrNotPositiveDefinite = errors.New("linalg: matrix is not positive definite")

	// ErrRankDeficient reports that the matrix of a least-squares problem has
	// numerically dependent columns. See [LeastSquares.Factor] for the
	// tolerance.
	ErrRankDeficient = errors.New("linalg: matrix is rank deficient")

	// ErrNonFinite reports a NaN or an infinity in the input, or a result that
	// is not finite.
	ErrNonFinite = errors.New("linalg: non-finite value")

	// ErrNotFactored reports a solve on a workspace that holds no
	// factorisation yet.
	ErrNotFactored = errors.New("linalg: no factorisation")

	// ErrNoConvergence reports that an iteration reached its limit before it
	// met its stopping test.
	ErrNoConvergence = errors.New("linalg: iteration did not converge")
)

// errSolution is the error of a least-squares solution that is not finite. It
// is made once, so that returning it does not allocate.
var errSolution = fmt.Errorf("%w: the least-squares solution", ErrNonFinite)

// rankError is the [ErrRankDeficient] of a factorisation that stopped at the
// given rank. The least-squares workspaces hold one for every rank they can
// stop at and return a pointer to it: a caller that raises its damping until a
// matrix is accepted meets this error in a loop, which must not allocate. The
// values never change, so an error that a caller keeps stays valid.
type rankError struct {
	rank, cols int
}

func newRankErrors(cols int) []rankError {
	errs := make([]rankError, cols)
	for rank := range errs {
		errs[rank] = rankError{rank: rank, cols: cols}
	}

	return errs
}

func (e *rankError) Error() string {
	return fmt.Sprintf("%v: rank %d of %d columns", ErrRankDeficient, e.rank, e.cols)
}

func (e *rankError) Unwrap() error { return ErrRankDeficient }
