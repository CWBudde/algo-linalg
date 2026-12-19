package optimize

import (
	"fmt"
	"math"

	"github.com/cwbudde/algo-linalg"
)

const (
	lmDefaultMaxIterations     = 1000
	lmDefaultGradientTolerance = 1e-10
	lmDefaultFunctionTolerance = 1e-14
	lmDefaultStepTolerance     = 1e-10
	lmDefaultDamping           = 1e-3

	// The damping parameter is kept above lmMinDamping times the largest
	// damping for which a step is the model's own (see [lmState.try]), and in
	// any case above the smallest normal float64, so that it can always grow
	// again. The run ends when it exceeds lmMaxDamping: a step that short
	// cannot change the fit.
	lmMinDamping  = 1e-20
	lmMaxDamping  = 1e30
	lmTinyDamping = 0x1p-1022

	// vanished is the fraction of its norm at the current point below which a
	// column of the Jacobian at a trial point counts as gone: the machine
	// precision.
	vanished = 0x1p-52
)

// differenceStep is the step of the central differences relative to the size
// of the parameter: the cube root of the machine precision, which balances
// their truncation error against the rounding error of the residuals.
var differenceStep = math.Cbrt(0x1p-52)

// ResidualFunc evaluates the residual vector r(x) of a nonlinear least-squares
// problem and stores it in r. len(x) is the number of parameters, len(r) the
// number of residuals. Both slices are owned by the caller: the function must
// not keep them, and must not modify x. It must be deterministic.
//
// For a curve fit, r[i] is model(x, tᵢ) − yᵢ, divided by the standard
// deviation of yᵢ if the samples are weighted. A NaN or an infinity in r marks
// x as outside the domain; [LevenbergMarquardt] then shortens the step.
type ResidualFunc func(x, r []float64)

// JacobianFunc evaluates the Jacobian of the residuals at x and stores it in
// jac, row-major with one row per residual: jac[i*len(x)+j] = ∂r[i]/∂x[j].
// len(jac) is the number of residuals times len(x). The function must write
// every entry, must not keep the slices and must not modify x.
type JacobianFunc func(x, jac []float64)

// LMOptions configures [LevenbergMarquardt]. The zero value selects every
// default. For each tolerance, zero selects the default and a negative value
// disables the test.
type LMOptions struct {
	// MaxIterations is the largest number of trial steps, accepted or not.
	// Zero or less selects 1000.
	MaxIterations int

	// GradientTolerance stops the run with [StatusGradientTolerance] when the
	// residual is orthogonal to every column of the Jacobian to this
	// tolerance: maxⱼ |Jⱼᵀr| / (‖Jⱼ‖·‖r‖), the largest cosine of an angle
	// between the residual and a column, is at most this value. The measure
	// does not depend on the units of the parameters or of the residuals.
	// The default is 1e-10.
	GradientTolerance float64

	// FunctionTolerance stops the run with [StatusFunctionTolerance] when an
	// accepted step reduces the sum of squares by at most this fraction, and
	// the linear model predicted no more either. Only a step that the damping
	// has not shortened counts; see StepTolerance. The default is 1e-14.
	FunctionTolerance float64

	// StepTolerance stops the run with [StatusStepTolerance] when a step is at
	// most this fraction of the parameter vector, both measured in the scaled
	// norm ‖D·‖ of the damping. The test applies to a rejected step as well:
	// a step that short which does not improve the fit ends the run.
	//
	// Only a step of the model's own counts: one for which the damping
	// λ·Dⱼ² that is added to each diagonal entry of JᵀJ does not exceed the
	// entry ‖Jⱼ‖² itself. A step that is short because the damping is large
	// says nothing about the distance to a minimum; a run whose steps are all
	// of that kind ends with [StatusNoProgress]. The default is 1e-10.
	StepTolerance float64

	// InitialDamping is the first damping parameter λ, relative to the scaled
	// diagonal: the step solves (JᵀJ + λ·D²)·δ = −Jᵀr. A small value trusts
	// the Gauss–Newton step from the start, a large one begins with short
	// gradient steps. Zero or less selects 1e-3. Above about 1e16 the first
	// step no longer changes a parameter of unit scale, and the run ends
	// where it started with [StatusNoProgress].
	InitialDamping float64

	// TypicalSize holds a typical magnitude of each parameter, for the
	// finite-difference Jacobian: parameter j is perturbed by
	// ε^(1/3)·max(|x[j]|, TypicalSize[j]), about 6e-6 times the larger of the
	// two (Dennis & Schnabel 1983). It is what keeps the step sensible when
	// the parameter passes through zero. An empty slice selects, for every
	// parameter, the magnitude of its starting value, or 1 if it starts at
	// zero; an entry that is zero or less selects the same for its own.
	//
	// Set it for a parameter whose starting value says nothing about its
	// size. A start at zero for a parameter of the order 1e-9 gets a step of
	// 6e-6, far too long. A start at 1e-18 that stands for "nearly zero" gets
	// a step of 6e-24, below the rounding of the residuals: its column of the
	// Jacobian is then zero and the call returns [ErrSingularJacobian]. Its
	// length must be len(x) and its entries finite. The slice is read during
	// the call and not kept. It has no effect when a Jacobian function is
	// given.
	TypicalSize []float64
}

// LMResult describes the end of a [LevenbergMarquardt] run.
type LMResult struct {
	// SumSquares is ‖r‖², the sum of the squared residuals, at the final
	// point.
	SumSquares float64

	// GradientNorm is ‖Jᵀr‖∞ at the final point: half the largest magnitude
	// of an entry of the gradient of SumSquares.
	GradientNorm float64

	// Iterations is the number of trial steps, accepted or not.
	Iterations int

	// Evaluations is the number of calls of the residual function, including
	// those of the finite-difference Jacobian.
	Evaluations int

	// JacobianEvaluations is the number of Jacobians, analytic or by finite
	// differences.
	JacobianEvaluations int

	// Status says why the run ended.
	Status Status
}

// LevenbergMarquardt minimises ‖r(x)‖², the sum of squares of m residuals in
// len(x) parameters, by the Levenberg–Marquardt method. See the package
// documentation for the method and its sources.
//
// x holds the starting point and is overwritten by the final one, whose sum of
// squares is the lowest that the run found, up to a relative 1e-10: that is
// the slack granted to the rounding error of the sum, see the package
// documentation. m is the number of residuals and must be at least len(x).
// jacobian may be nil; the Jacobian is then approximated by central
// differences, which costs 2·len(x) residual evaluations each time and needs
// the residual to exist a step of 6e-6·max(|x[j]|, TypicalSize[j]) to either
// side of every parameter; see [LMOptions.TypicalSize].
//
// LevenbergMarquardt allocates its working storage, about four matrices of
// m×len(x) values, once per call and nothing per iteration. Each trial step
// factors an (m+len(x))×len(x) matrix, so the cost is O(m·len(x)²) per step:
// the function is meant for a handful to some dozens of parameters. It starts
// no goroutines.
//
// A run that ends is not an error: [LMResult.Status] says whether a tolerance
// was met ([Status.Converged]), the iteration limit was reached, or no step
// of any length improved the fit. LevenbergMarquardt returns
//
//   - [ErrNilFunction] for a nil residual function,
//   - [ErrDimension] if len(x) is 0 or m < len(x), or if
//     [LMOptions.TypicalSize] is neither empty nor of length len(x),
//   - [ErrNonFinite] if x or [LMOptions.TypicalSize] holds a NaN or an
//     infinity, or if the residual or the Jacobian at the starting point
//     does,
//   - [ErrSingularJacobian] if a column of the Jacobian at the starting point
//     is entirely zero. Such a parameter has no influence on the residuals
//     there, the damping has no scale for it, and no step is defined.
//
// x is unchanged after an error. Later in the run the same conditions are not
// errors: a trial point at which the residual or the Jacobian is not finite,
// or at which a column of the Jacobian is zero or below 2⁻⁵² of its norm at
// the current point, counts as a failed step, and the next step is shorter.
//
// A Jacobian that is rank deficient without a zero column, as when two
// parameters act only through their sum, is not an error either: the damping
// keeps the step defined, and the run converges to one of the equally good
// points.
func LevenbergMarquardt(residual ResidualFunc, jacobian JacobianFunc, x []float64, m int, opts LMOptions) (LMResult, error) {
	if residual == nil {
		return LMResult{}, fmt.Errorf("%w: LevenbergMarquardt residual", ErrNilFunction)
	}

	n := len(x)
	if n == 0 || m < n {
		return LMResult{}, fmt.Errorf("%w: LevenbergMarquardt with %d parameters and %d residuals", ErrDimension, n, m)
	}

	if !allFinite(x) {
		return LMResult{}, fmt.Errorf("%w: LevenbergMarquardt starting point", ErrNonFinite)
	}

	if len(opts.TypicalSize) != 0 && len(opts.TypicalSize) != n {
		return LMResult{}, fmt.Errorf("%w: LevenbergMarquardt with %d parameters and %d typical sizes", ErrDimension, n, len(opts.TypicalSize))
	}

	if !allFinite(opts.TypicalSize) {
		return LMResult{}, fmt.Errorf("%w: LevenbergMarquardt typical sizes", ErrNonFinite)
	}

	state, err := newLMState(residual, jacobian, x, m)
	if err != nil {
		return LMResult{}, err
	}

	if jacobian == nil {
		state.typical = make([]float64, n)

		for j, start := range x {
			size := 0.0
			if len(opts.TypicalSize) != 0 {
				size = opts.TypicalSize[j]
			}

			if size <= 0 {
				size = math.Abs(start)
			}

			if size == 0 {
				size = 1
			}

			state.typical[j] = size
		}
	}

	return state.run(resolveLMOptions(opts))
}

// resolveLMOptions replaces every zero of opts by its default.
func resolveLMOptions(opts LMOptions) LMOptions {
	if opts.MaxIterations <= 0 {
		opts.MaxIterations = lmDefaultMaxIterations
	}

	if opts.GradientTolerance == 0 {
		opts.GradientTolerance = lmDefaultGradientTolerance
	}

	if opts.FunctionTolerance == 0 {
		opts.FunctionTolerance = lmDefaultFunctionTolerance
	}

	if opts.StepTolerance == 0 {
		opts.StepTolerance = lmDefaultStepTolerance
	}

	if !(opts.InitialDamping > 0) {
		opts.InitialDamping = lmDefaultDamping
	}

	return opts
}

// lmState is the working storage of one [LevenbergMarquardt] run.
type lmState struct {
	residual ResidualFunc
	jacobian JacobianFunc
	m, n     int

	// The current point with its residual, Jacobian and column norms, and the
	// same four for the trial point. An accepted step swaps them.
	x, xTrial         []float64
	r, rTrial         []float64
	jac, jacTrial     []float64
	norms, normsTrial []float64

	// scale is D, the diagonal of the damping: the largest norm that each
	// column of the Jacobian has had at an accepted point.
	scale []float64

	// system is the (m+n)×n matrix of the damped step in the scaled unknowns
	// z = D·δ: the Jacobian with its columns divided by D on top, √λ·I below.
	// target is its right-hand side, −r followed by zeros.
	system []float64
	target []float64
	z      []float64
	solver *linalg.LeastSquares

	// probe, plus and minus serve the central differences. typical holds the
	// resolved [LMOptions.TypicalSize], one positive value per parameter.
	probe, plus, minus []float64
	typical            []float64

	// squares and orthogonality describe the current point; lowest is the
	// lowest sum of squares of any point so far.
	squares       float64
	lowest        float64
	orthogonality float64
	result        LMResult

	// reach is the largest damping for which a step is the model's own; see
	// [lmState.try].
	reach float64
}

func newLMState(residual ResidualFunc, jacobian JacobianFunc, x []float64, m int) (*lmState, error) {
	n := len(x)

	solver, err := linalg.NewLeastSquares(m+n, n)
	if err != nil {
		return nil, err
	}

	st := &lmState{
		residual:   residual,
		jacobian:   jacobian,
		m:          m,
		n:          n,
		x:          x,
		xTrial:     make([]float64, n),
		r:          make([]float64, m),
		rTrial:     make([]float64, m),
		jac:        make([]float64, m*n),
		jacTrial:   make([]float64, m*n),
		norms:      make([]float64, n),
		normsTrial: make([]float64, n),
		scale:      make([]float64, n),
		system:     make([]float64, (m+n)*n),
		target:     make([]float64, m+n),
		z:          make([]float64, n),
		solver:     solver,
	}

	if jacobian == nil {
		st.probe = make([]float64, n)
		st.plus = make([]float64, m)
		st.minus = make([]float64, m)
	}

	return st, nil
}

// run is the iteration. The damping parameter follows Nielsen (1999): after an
// accepted step it is multiplied by max(1/3, 1 − (2ρ−1)³), where ρ is the
// ratio of the achieved to the predicted reduction, and after a rejected step
// by a factor that doubles with every rejection in a row.
func (st *lmState) run(opts LMOptions) (LMResult, error) {
	st.residual(st.x, st.rTrial)
	st.result.Evaluations = 1

	squares := sumSquares(st.rTrial)
	st.result.SumSquares = squares

	if !isFinite(squares) {
		return st.result, fmt.Errorf("%w: residual at the starting point", ErrNonFinite)
	}

	gradientNorm, orthogonality, fault, column := st.linearise(st.x, squares)
	if fault != lmSound {
		return st.result, fault.err(column)
	}

	st.lowest = squares
	st.adopt(squares, gradientNorm, orthogonality)

	damping, growth := opts.InitialDamping, 2.0

	for {
		if opts.GradientTolerance >= 0 && st.orthogonality <= opts.GradientTolerance {
			st.result.Status = StatusGradientTolerance

			break
		}

		if st.result.Iterations >= opts.MaxIterations {
			st.result.Status = StatusMaxIterations

			break
		}

		st.result.Iterations++

		accepted, small, flat, ratio := st.try(damping, opts)
		if accepted {
			cube := 2*ratio - 1
			damping = max(damping*max(1.0/3, 1-cube*cube*cube), lmMinDamping*st.reach, lmTinyDamping)
			growth = 2

			if flat {
				st.result.Status = StatusFunctionTolerance

				break
			}

			if small {
				st.result.Status = StatusStepTolerance

				break
			}

			continue
		}

		// A step of the model's own that is already negligible and still
		// does not improve the fit: the point is as good as the arithmetic
		// allows.
		if small {
			st.result.Status = StatusStepTolerance

			break
		}

		damping *= growth
		growth *= 2

		if damping > lmMaxDamping {
			st.result.Status = StatusNoProgress

			break
		}
	}

	return st.result, nil
}

// try computes the step for the given damping and moves to the trial point if
// that is an improvement and the Jacobian there is usable. It reports whether
// it moved, whether the step met the step tolerance, whether the reduction met
// the function tolerance, and the ratio of the achieved to the predicted
// reduction.
//
// An improvement is a sum of squares below the lowest one so far. Close to a
// minimum with a residual, the reduction of a step falls below the rounding
// error of the sum while the gradient Jᵀr is still accurate. A trial point
// whose sum of squares is within [valueSlack] of the lowest is therefore also
// accepted if the residual is more nearly orthogonal to the columns of the
// Jacobian there than at the current point. This is the counterpart of the
// approximate Wolfe condition in [LBFGS].
//
// That gradient test, and the two tolerances, apply only to a step that is the
// model's own: one for which the damping λ·Dⱼ² that is added to each diagonal
// entry of JᵀJ is no larger than the entry ‖Jⱼ‖² itself, that is,
// λ ≤ minⱼ (‖Jⱼ‖/Dⱼ)² = reach. More damping than that more than doubles a
// diagonal entry: taken by itself, that parameter then moves by less than
// half of what the linear model asks for, either because λ has grown over
// failed steps or because its column is now short beside its scale Dⱼ. Such a
// step is short because of the damping; its length, and the small reduction
// it predicts, say nothing about the distance to a minimum.
func (st *lmState) try(damping float64, opts LMOptions) (accepted, small, flat bool, ratio float64) {
	if !st.solve(damping) {
		// The damped system is singular to working precision, or the damping
		// is not finite. More damping cures the first.
		return false, false, false, 0
	}

	stepSquares := sumSquares(st.z)
	own := damping <= st.reach

	small = own && opts.StepTolerance >= 0 &&
		math.Sqrt(stepSquares) <= opts.StepTolerance*(st.scaledNorm()+opts.StepTolerance)

	for j, z := range st.z {
		st.xTrial[j] = st.x[j] + z/st.scale[j]
	}

	st.residual(st.xTrial, st.rTrial)
	st.result.Evaluations++

	trialSquares := sumSquares(st.rTrial)
	lower := trialSquares < st.lowest

	// The gradient is taken as evidence only for a step of the model's own.
	// A step that the damping has shortened and that does not lower the sum
	// has failed; accepting it would let the run creep on steps too short to
	// matter.
	if !isFinite(trialSquares) || !(lower || (own && trialSquares <= st.lowest+valueSlack*st.lowest)) {
		return false, small, false, 0
	}

	// The reduction that the linear model promises for the step:
	// ‖r‖² − ‖r + J·δ‖² = ‖J·δ‖² + 2λ‖D·δ‖², an identity that holds for the
	// solution of the damped system and has no cancellation.
	actual := st.squares - trialSquares
	predicted := st.modelCurvature() + 2*damping*stepSquares

	gradientNorm, orthogonality, fault, _ := st.linearise(st.xTrial, trialSquares)
	if fault != lmSound || (!lower && !(orthogonality < st.orthogonality)) {
		return false, small, false, 0
	}

	flat = own && opts.FunctionTolerance >= 0 &&
		actual <= opts.FunctionTolerance*st.squares && predicted <= opts.FunctionTolerance*st.squares

	// Where the sum of squares cannot judge the step, the ratio is the one
	// that leaves the damping as it is.
	ratio = 0.5
	if lower && actual > 0 && predicted > 0 {
		ratio = actual / predicted
	}

	copy(st.x, st.xTrial)
	st.lowest = min(st.lowest, trialSquares)
	st.adopt(trialSquares, gradientNorm, orthogonality)

	return true, small, flat, ratio
}

// lmFault says what makes a Jacobian unusable.
type lmFault int

const (
	// lmSound is a usable Jacobian.
	lmSound lmFault = iota

	// lmNonFinite is a column with a NaN or an infinity, or one whose norm
	// overflows.
	lmNonFinite

	// lmVanished is a column that is zero, or negligible beside what it is at
	// the current point.
	lmVanished
)

// err describes the fault of the given column as an error. Only the Jacobian
// at the starting point is reported that way; later a fault rejects the trial
// point, which must not allocate.
func (f lmFault) err(column int) error {
	if f == lmVanished {
		return fmt.Errorf("%w: column %d is zero, the parameter has no influence", ErrSingularJacobian, column)
	}

	return fmt.Errorf("%w: column %d of the Jacobian", ErrNonFinite, column)
}

// linearise evaluates the Jacobian at point, whose residual is in rTrial with
// the sum of squares squares, into jacTrial, and the norms of its columns into
// normsTrial. It returns the two measures of the gradient Jᵀr at that point:
// its largest entry, and the largest cosine between the residual and a column.
// If a column is unusable it returns the fault and the index of the column
// instead.
func (st *lmState) linearise(point []float64, squares float64) (gradientNorm, orthogonality float64, fault lmFault, column int) {
	m, n := st.m, st.n

	if st.jacobian != nil {
		st.jacobian(point, st.jacTrial)
	} else {
		st.differences(point)
	}

	st.result.JacobianEvaluations++

	residualNorm := math.Sqrt(squares)

	for j := range n {
		columnSquares, gradient := 0.0, 0.0

		for i := range m {
			entry := st.jacTrial[i*n+j]
			columnSquares += entry * entry
			gradient += entry * st.rTrial[i]
		}

		if !isFinite(columnSquares) || !isFinite(gradient) {
			return 0, 0, lmNonFinite, j
		}

		// A column that is zero, or has shrunk to the rounding error of what
		// it is at the current point, says that its parameter has lost all
		// influence on the way there. The comparison is with the current
		// point, whose norms are zero before the first one is adopted, and
		// not with the largest norm of the run: a column may fade by any
		// factor over several steps and still be followed.
		norm := math.Sqrt(columnSquares)
		if norm <= vanished*st.norms[j] {
			return 0, 0, lmVanished, j
		}

		st.normsTrial[j] = norm
		gradientNorm = max(gradientNorm, math.Abs(gradient))

		if residualNorm > 0 {
			orthogonality = max(orthogonality, math.Abs(gradient)/(norm*residualNorm))
		}
	}

	return gradientNorm, orthogonality, lmSound, 0
}

// adopt makes the trial point, which [lmState.linearise] has just examined,
// the current one: it swaps the buffers, lets the scaling D grow and rebuilds
// the upper part of the damped system.
func (st *lmState) adopt(squares, gradientNorm, orthogonality float64) {
	n := st.n

	st.r, st.rTrial = st.rTrial, st.r
	st.jac, st.jacTrial = st.jacTrial, st.jac
	st.norms, st.normsTrial = st.normsTrial, st.norms

	st.squares = squares
	st.orthogonality = orthogonality
	st.result.SumSquares = squares
	st.result.GradientNorm = gradientNorm

	// Moré (1978): the scale never shrinks, which keeps a column that fades
	// during the iteration from inflating its own step. The price is a
	// damping λ·Dⱼ² that outweighs a faded column long before λ is large;
	// reach is the λ up to which it does not.
	st.reach = 1

	for j, norm := range st.norms {
		st.scale[j] = max(st.scale[j], norm)

		ratio := norm / st.scale[j]
		st.reach = min(st.reach, ratio*ratio)
	}

	for i := range st.m {
		row := st.system[i*n : (i+1)*n]
		for j, entry := range st.jac[i*n : (i+1)*n] {
			row[j] = entry / st.scale[j]
		}

		st.target[i] = -st.r[i]
	}
}

// differences fills jacTrial with the Jacobian at point by central
// differences. The step for parameter j is ε^(1/3)·max(|xⱼ|, typicalⱼ), the
// rule of Dennis & Schnabel (1983): relative to the parameter, but never
// below what its typical size asks for, so that the step does not collapse
// when the parameter passes through zero.
func (st *lmState) differences(point []float64) {
	n := st.n

	copy(st.probe, point)

	for j, value := range point {
		step := differenceStep * max(math.Abs(value), st.typical[j])

		st.probe[j] = value + step
		st.residual(st.probe, st.plus)

		forward := st.probe[j]

		st.probe[j] = value - step
		st.residual(st.probe, st.minus)

		// The width that was really used, after rounding.
		width := forward - st.probe[j]
		st.probe[j] = value

		for i := range st.plus {
			st.jacTrial[i*n+j] = (st.plus[i] - st.minus[i]) / width
		}
	}

	st.result.Evaluations += 2 * n
}

// solve computes the scaled step z for the given damping: the least-squares
// solution of [J·D⁻¹; √λ·I]·z = [−r; 0], which is the solution of the damped
// normal equations (JᵀJ + λ·D²)·δ = −Jᵀr with δ = D⁻¹·z, without forming
// JᵀJ. It reports false if the system is rank deficient or the step is not
// finite.
func (st *lmState) solve(damping float64) bool {
	m, n := st.m, st.n
	root := math.Sqrt(damping)

	for j := range n {
		st.system[(m+j)*n+j] = root
	}

	if st.solver.Factor(st.system) != nil {
		return false
	}

	return st.solver.Solve(st.z, st.target) == nil
}

// modelCurvature returns ‖J·δ‖² for the step in z: the second-order term of
// the linear model along the step.
func (st *lmState) modelCurvature() float64 {
	n := st.n
	sum := 0.0

	for i := range st.m {
		product := dot(st.system[i*n:(i+1)*n], st.z)
		sum += product * product
	}

	return sum
}

// scaledNorm returns ‖D·x‖.
func (st *lmState) scaledNorm() float64 {
	sum := 0.0

	for j, value := range st.x {
		scaled := st.scale[j] * value
		sum += scaled * scaled
	}

	return math.Sqrt(sum)
}

func sumSquares(values []float64) float64 {
	sum := 0.0
	for _, v := range values {
		sum += v * v
	}

	return sum
}
