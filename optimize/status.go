package optimize

import (
	"errors"
	"fmt"

	"github.com/cwbudde/algo-linalg"
)

// Sentinel errors. Every error this package returns wraps exactly one of them,
// so callers test with [errors.Is]. An error means that no result could be
// produced; a run that ends without meeting a tolerance is not an error and
// reports a [Status].
var (
	// ErrDimension reports an empty parameter vector or, for
	// [LevenbergMarquardt], fewer residuals than parameters or typical sizes
	// whose number is not that of the parameters. It is
	// [linalg.ErrDimension].
	ErrDimension = linalg.ErrDimension

	// ErrNonFinite reports a NaN or an infinity in the starting point, in the
	// value, gradient, residual or Jacobian at the starting point, or in
	// [LMOptions.TypicalSize]. It is [linalg.ErrNonFinite].
	ErrNonFinite = linalg.ErrNonFinite

	// ErrNilFunction reports a nil objective or residual function.
	ErrNilFunction = errors.New("optimize: nil function")

	// ErrSingularJacobian reports a Jacobian for which no
	// Levenberg–Marquardt step exists; see [LevenbergMarquardt].
	ErrSingularJacobian = errors.New("optimize: singular Jacobian")
)

// Status says why a minimisation ended.
type Status int

const (
	// StatusNone is the zero value. It accompanies an error: no stopping test
	// was met.
	StatusNone Status = iota

	// StatusGradientTolerance means the gradient test was met: the point is
	// stationary to the requested tolerance.
	StatusGradientTolerance

	// StatusFunctionTolerance means the last step reduced the function by no
	// more than the requested relative amount.
	StatusFunctionTolerance

	// StatusStepTolerance means the step has become smaller than the requested
	// fraction of the point itself, and not because the damping shortened
	// it; see [LMOptions.StepTolerance].
	StatusStepTolerance

	// StatusMaxIterations means the iteration limit was reached first. The
	// result is the best point so far, not a minimum.
	StatusMaxIterations

	// StatusNoProgress means the method could not improve the point any
	// further although no tolerance was met: [LBFGS] found no lower point
	// along a descent direction, or the latest half of its iterations brought
	// neither a lower value nor a smaller gradient; [LevenbergMarquardt]
	// found no step of any length that improves the fit. That is where a run
	// ends when a tolerance asks for more than the arithmetic of the function
	// can deliver, when the function has no finite value around the point,
	// and when the derivatives do not belong to the function.
	StatusNoProgress
)

// Converged reports whether the run ended because a tolerance was met, as
// opposed to a limit or a failure.
func (s Status) Converged() bool {
	return s == StatusGradientTolerance || s == StatusFunctionTolerance || s == StatusStepTolerance
}

// String returns a short description of the status.
func (s Status) String() string {
	switch s {
	case StatusNone:
		return "none"
	case StatusGradientTolerance:
		return "gradient tolerance reached"
	case StatusFunctionTolerance:
		return "function tolerance reached"
	case StatusStepTolerance:
		return "step tolerance reached"
	case StatusMaxIterations:
		return "iteration limit reached"
	case StatusNoProgress:
		return "no further progress"
	default:
		return fmt.Sprintf("Status(%d)", int(s))
	}
}
