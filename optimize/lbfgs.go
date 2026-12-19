package optimize

import (
	"fmt"
	"math"
)

const (
	lbfgsDefaultMemory            = 10
	lbfgsDefaultMaxIterations     = 1000
	lbfgsDefaultGradientTolerance = 1e-8

	// The constants of the two Wolfe conditions. 1e-4 and 0.9 are the values
	// Liu & Nocedal (1989) use; 0.9 asks for little accuracy along the line,
	// which suits a quasi-Newton direction whose natural step is 1.
	wolfeDecrease  = 1e-4
	wolfeCurvature = 0.9

	// lineSearchEvaluations bounds one line search. Sixty halvings shrink the
	// step by 2⁻⁶⁰, below the resolution of float64 relative to the first
	// trial.
	lineSearchEvaluations = 60

	// curvatureFloor is the smallest cosine between a step and its gradient
	// change for which the pair is stored.
	curvatureFloor = 1e-12

	// valueSlack is the relative amount by which a function value may exceed
	// the lowest one found and still count as "not higher", when the slope
	// along the search direction confirms the descent. Near a minimum the
	// decrease of a step falls below the rounding error of the function long
	// before the gradient stops being informative; without the slack the run
	// would end there. Hager & Zhang (2005) use 1e-6; the smaller value keeps
	// the result closer to monotone.
	valueSlack = 1e-10

	// stallFloor is the smallest number of iterations in a row without a new
	// lowest value and without a new smallest gradient norm that ends a run;
	// see [stalled].
	stallFloor = 20

	// lbfgsMaxStorage bounds the number of float64 in one buffer, so that make
	// does not panic on the length: 2⁴⁷ bytes on a 64-bit platform, half of
	// the address space on a 32-bit one.
	lbfgsMaxStorage = min(math.MaxInt/8, 1<<44)
)

// Objective evaluates the function at x, stores its gradient in grad and
// returns the value. Both slices have the length of the parameter vector and
// are owned by the caller: the function must not keep them, and must not
// modify x. It must be deterministic.
//
// A value that is NaN or infinite, or a gradient with such an entry, marks x
// as outside the domain. [LBFGS] then shortens the step.
type Objective func(x, grad []float64) float64

// LBFGSOptions configures [LBFGS]. The zero value selects every default.
type LBFGSOptions struct {
	// Memory is the number of curvature pairs kept, usually 3 to 20. Zero or
	// less selects 10. The run allocates 2·Memory vectors of len(x) whether or
	// not it gets to fill them; a Memory whose vectors no slice can hold is an
	// [ErrDimension].
	Memory int

	// MaxIterations is the largest number of accepted steps. Zero or less
	// selects 1000.
	MaxIterations int

	// GradientTolerance stops the run with [StatusGradientTolerance] when the
	// largest magnitude of a gradient entry, ‖g‖∞, is at most this value. It
	// is absolute: scale it with the function. Zero selects 1e-8, a negative
	// value disables the test. A gradient that is exactly zero ends the run
	// with this status in either case.
	GradientTolerance float64

	// FunctionTolerance stops the run with [StatusFunctionTolerance] when a
	// step reduces the value by at most this fraction of
	// max(|f| before, |f| after, 1). A step that raises the value, which the
	// slack of the line search permits within the rounding error of the
	// function, is not such a reduction and does not stop the run. Zero or
	// less disables the test, which is the default.
	FunctionTolerance float64
}

// LBFGSResult describes the end of an [LBFGS] run.
type LBFGSResult struct {
	// Value is the function value at the final point.
	Value float64

	// GradientNorm is ‖g‖∞ at the final point.
	GradientNorm float64

	// Iterations is the number of accepted steps.
	Iterations int

	// Evaluations is the number of calls of the objective.
	Evaluations int

	// Status says why the run ended.
	Status Status
}

// LBFGS minimises a smooth function of len(x) variables without constraints,
// by the limited-memory BFGS method with a line search for the weak Wolfe
// conditions. See the package documentation for the method and its sources.
//
// x holds the starting point and is overwritten by the final iterate. Its
// value is the lowest that the run found, up to a relative 1e-10: that is the
// slack the line search grants to the rounding error of the function, see the
// package documentation. The function need not be convex; the result is then
// a local minimum, or a stationary point.
//
// LBFGS allocates its working storage, 2·Memory+4 vectors of len(x), once per
// call and nothing per iteration. It starts no goroutines and calls the
// objective from the calling goroutine only.
//
// A run that ends is not an error: [LBFGSResult.Status] says whether a
// tolerance was met ([Status.Converged]), the iteration limit was reached, or
// no further progress was possible. LBFGS returns [ErrNilFunction] for a nil
// objective, [ErrDimension] for an empty x or a Memory too large for len(x),
// and [ErrNonFinite] if x, the value at x or the gradient at x holds a NaN or
// an infinity. x is unchanged after an error.
func LBFGS(objective Objective, x []float64, opts LBFGSOptions) (LBFGSResult, error) {
	if objective == nil {
		return LBFGSResult{}, fmt.Errorf("%w: LBFGS objective", ErrNilFunction)
	}

	if len(x) == 0 {
		return LBFGSResult{}, fmt.Errorf("%w: LBFGS needs at least one variable", ErrDimension)
	}

	if !allFinite(x) {
		return LBFGSResult{}, fmt.Errorf("%w: LBFGS starting point", ErrNonFinite)
	}

	memory := opts.Memory
	if memory <= 0 {
		memory = lbfgsDefaultMemory
	}

	if memory > lbfgsMaxStorage/len(x) {
		return LBFGSResult{}, fmt.Errorf("%w: LBFGS memory of %d pairs for %d variables", ErrDimension, memory, len(x))
	}

	maxIterations := opts.MaxIterations
	if maxIterations <= 0 {
		maxIterations = lbfgsDefaultMaxIterations
	}

	gradientTolerance := opts.GradientTolerance
	if gradientTolerance == 0 {
		gradientTolerance = lbfgsDefaultGradientTolerance
	}

	state := newLBFGSState(objective, x, memory)

	value := objective(x, state.grad)
	result := LBFGSResult{Value: value, GradientNorm: infinityNorm(state.grad), Evaluations: 1}

	if !isFinite(value) || !allFinite(state.grad) {
		return result, fmt.Errorf("%w: LBFGS objective or gradient at the starting point", ErrNonFinite)
	}

	state.lowest = value
	smallestGradient := result.GradientNorm
	idle := 0

	for {
		// A gradient of exactly zero leaves no direction to search, whatever
		// the tolerance says.
		if result.GradientNorm == 0 || (gradientTolerance >= 0 && result.GradientNorm <= gradientTolerance) {
			result.Status = StatusGradientTolerance

			break
		}

		if result.Iterations >= maxIterations {
			result.Status = StatusMaxIterations

			break
		}

		next, ok := state.step(value)
		if !ok {
			result.Status = StatusNoProgress

			break
		}

		decrease := value - next
		scale := max(math.Abs(value), math.Abs(next), 1)

		value = next
		result.Value = next
		result.GradientNorm = infinityNorm(state.grad)
		result.Iterations++

		// The slack of the line search lets a step through that raises the
		// value. That is not a small reduction.
		if opts.FunctionTolerance > 0 && decrease >= 0 && decrease <= opts.FunctionTolerance*scale {
			result.Status = StatusFunctionTolerance

			break
		}

		// Progress is a new lowest value or a new smallest gradient norm.
		if next < state.lowest || result.GradientNorm < smallestGradient {
			idle = 0
		} else if idle++; stalled(idle, result.Iterations) {
			result.Status = StatusNoProgress

			break
		}

		state.lowest = min(state.lowest, next)
		smallestGradient = min(smallestGradient, result.GradientNorm)
	}

	result.Evaluations = state.evaluations

	return result, nil
}

// stalled reports whether a run of the given number of iterations has stopped
// making progress, idle being the number of its latest iterations that brought
// neither a new lowest value nor a new smallest gradient norm.
//
// Once the value is at its rounding error only the gradient can show progress,
// and the gradient norm of L-BFGS does not fall monotonically: on an
// ill-conditioned function it goes hundreds of iterations without a new
// smallest value while the run is converging. No fixed number of idle
// iterations tells that from a gradient that has reached its own rounding
// error. Their share of the run does: it stayed below one fifth in every
// converging run that was measured, with condition numbers up to 1e8, while a
// run that has used up the precision of its function is idle from then on. A
// run therefore counts as stalled when the idle iterations make up half of
// it, and are at least [stallFloor]. It costs such a run as many iterations
// again as it needed to get there.
func stalled(idle, iterations int) bool {
	return idle >= stallFloor && 2*idle >= iterations
}

// lbfgsState is the working storage of one [LBFGS] run.
type lbfgsState struct {
	objective Objective
	memory    int

	x, grad          []float64
	trial, trialGrad []float64
	direction        []float64

	// The curvature pairs live in a ring: pair i, counted from the oldest, is
	// row (head+i) mod memory of s and y.
	s, y       []float64
	rho, alpha []float64
	gamma      float64
	count      int
	head       int

	// lowest is the lowest function value of any iterate so far.
	lowest float64

	evaluations int
}

func newLBFGSState(objective Objective, x []float64, memory int) *lbfgsState {
	n := len(x)

	return &lbfgsState{
		objective:   objective,
		memory:      memory,
		x:           x,
		grad:        make([]float64, n),
		trial:       make([]float64, n),
		trialGrad:   make([]float64, n),
		direction:   make([]float64, n),
		s:           make([]float64, memory*n),
		y:           make([]float64, memory*n),
		rho:         make([]float64, memory),
		alpha:       make([]float64, memory),
		evaluations: 1,
	}
}

// step performs one iteration from the current point, whose value is value:
// it chooses a direction, searches along it and, on success, moves x and grad
// to the new point, stores the curvature pair and returns the new value.
func (st *lbfgsState) step(value float64) (float64, bool) {
	st.quasiNewtonDirection()

	slope := dot(st.direction, st.grad)

	// The stored curvature can stop describing the function, on a non-convex
	// one or through rounding or overflow; the direction is then not a
	// descent direction with a finite slope. Steepest descent always is one.
	if !(slope < 0) || math.IsInf(slope, -1) {
		slope = st.steepestDescent()
	}

	// The first trial step is 1 along either direction: a quasi-Newton
	// direction is scaled like a Newton step, and [lbfgsState.steepestDescent]
	// scales its own.
	next, ok := st.lineSearch(value, slope, 1)
	if !ok && st.count > 0 {
		// Before giving up, try the one direction that is certain to descend.
		slope = st.steepestDescent()
		next, ok = st.lineSearch(value, slope, 1)
	}

	if !ok {
		return value, false
	}

	st.storePair()

	copy(st.x, st.trial)
	copy(st.grad, st.trialGrad)

	return next, true
}

// steepestDescent discards the curvature pairs, sets the direction to the
// negative gradient divided by max(1, ‖g‖∞), and returns its slope.
//
// The length of the gradient says nothing about the distance to the minimum,
// so the direction is scaled such that the first trial step, 1, moves the
// largest coordinate by at most one unit. Scaling the direction rather than
// the step also keeps the slope, −‖g‖²/max(1, ‖g‖∞), finite for a gradient
// whose square is beyond the range of float64.
func (st *lbfgsState) steepestDescent() float64 {
	st.count, st.head = 0, 0

	scale := max(1, infinityNorm(st.grad))

	for i, g := range st.grad {
		st.direction[i] = -g / scale
	}

	return dot(st.direction, st.grad)
}

// quasiNewtonDirection writes −H·g into direction, where H is the inverse
// Hessian approximation defined by the stored pairs: the two-loop recursion of
// Nocedal (1980), started from the scaled identity γ·I with γ = sᵀy/yᵀy of
// the newest pair (Liu & Nocedal 1989).
func (st *lbfgsState) quasiNewtonDirection() {
	n := len(st.x)
	direction := st.direction

	copy(direction, st.grad)

	for i := st.count - 1; i >= 0; i-- {
		slot := (st.head + i) % st.memory
		s := st.s[slot*n : (slot+1)*n]
		y := st.y[slot*n : (slot+1)*n]

		st.alpha[slot] = st.rho[slot] * dot(s, direction)
		addScaled(direction, -st.alpha[slot], y)
	}

	if st.count > 0 {
		for i := range direction {
			direction[i] *= st.gamma
		}
	}

	for i := range st.count {
		slot := (st.head + i) % st.memory
		s := st.s[slot*n : (slot+1)*n]
		y := st.y[slot*n : (slot+1)*n]

		beta := st.rho[slot] * dot(y, direction)
		addScaled(direction, st.alpha[slot]-beta, s)
	}

	for i := range direction {
		direction[i] = -direction[i]
	}
}

// storePair adds s = trial − x and y = trialGrad − grad to the ring, replacing
// the oldest pair once the ring is full. A pair without positive curvature,
// sᵀy > 0, is not stored: it would make H indefinite. The line search
// guarantees the curvature except when it had to fall back to a point that
// only lowers the value.
func (st *lbfgsState) storePair() {
	var curvature, stepSquares, changeSquares float64

	for i := range st.x {
		s := st.trial[i] - st.x[i]
		y := st.trialGrad[i] - st.grad[i]

		curvature += s * y
		stepSquares += s * s
		changeSquares += y * y
	}

	if !(curvature > curvatureFloor*math.Sqrt(stepSquares)*math.Sqrt(changeSquares)) {
		return
	}

	slot := (st.head + st.count) % st.memory
	if st.count == st.memory {
		slot = st.head
		st.head = (st.head + 1) % st.memory
	} else {
		st.count++
	}

	n := len(st.x)
	s := st.s[slot*n : (slot+1)*n]
	y := st.y[slot*n : (slot+1)*n]

	for i := range st.x {
		s[i] = st.trial[i] - st.x[i]
		y[i] = st.trialGrad[i] - st.grad[i]
	}

	st.rho[slot] = 1 / curvature
	st.gamma = curvature / changeSquares
}

// lineSearch looks for a step t along direction that satisfies the weak Wolfe
// conditions,
//
//	f(x + t·d) ≤ f(x) + c₁·t·gᵀd    (sufficient decrease)
//	g(x + t·d)ᵀd ≥ c₂·gᵀd           (curvature)
//
// by bracketing: a step that violates the first condition, or lands where the
// function has no finite value, becomes the upper end of the bracket; a step
// that violates only the second becomes the lower end. The next trial is the
// midpoint of the bracket, or twice the step while there is no upper end.
//
// Where the decrease is smaller than the rounding error of f, the first
// condition cannot be tested. It is then replaced by its consequence for the
// slope, the approximate Wolfe condition of Hager & Zhang (2005),
//
//	g(x + t·d)ᵀd ≤ (2c₁ − 1)·gᵀd,
//
// which is accepted as long as the value stays within [valueSlack] of the
// lowest value found.
//
// On success the accepted point and its gradient are in trial and trialGrad
// and the value is returned. When the evaluations run out, the lower end of
// the bracket is accepted if it lowers the value. Otherwise the search fails.
func (st *lbfgsState) lineSearch(value, slope, step float64) (float64, bool) {
	lower, upper := 0.0, math.Inf(1)
	ceiling := st.lowest + valueSlack*math.Abs(st.lowest)

	for range lineSearchEvaluations {
		trialValue := st.evaluate(step)
		trialSlope := dot(st.trialGrad, st.direction)

		decreases := isFinite(trialValue) && isFinite(trialSlope) &&
			(trialValue <= value+wolfeDecrease*step*slope ||
				(trialValue <= ceiling && trialSlope <= (2*wolfeDecrease-1)*slope))

		switch {
		case !decreases:
			upper = step
		case trialSlope < wolfeCurvature*slope:
			lower = step
		default:
			return trialValue, true
		}

		next := 2 * step
		if !math.IsInf(upper, 1) {
			next = lower + 0.5*(upper-lower)
		}

		if next == lower || next == upper || math.IsInf(next, 1) {
			break
		}

		step = next
	}

	if lower > 0 {
		if trialValue := st.evaluate(lower); trialValue < value {
			return trialValue, true
		}
	}

	return value, false
}

// evaluate sets trial to x + step·direction and returns the value there,
// leaving the gradient in trialGrad.
func (st *lbfgsState) evaluate(step float64) float64 {
	for i, d := range st.direction {
		st.trial[i] = st.x[i] + step*d
	}

	st.evaluations++

	return st.objective(st.trial, st.trialGrad)
}

func dot(a, b []float64) float64 {
	sum := 0.0
	for i, v := range a {
		sum += v * b[i]
	}

	return sum
}

// addScaled adds factor·source to target.
func addScaled(target []float64, factor float64, source []float64) {
	for i, v := range source {
		target[i] += factor * v
	}
}

func infinityNorm(values []float64) float64 {
	largest := 0.0
	for _, v := range values {
		largest = max(largest, math.Abs(v))
	}

	return largest
}

func isFinite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

func allFinite(values []float64) bool {
	for _, v := range values {
		if !isFinite(v) {
			return false
		}
	}

	return true
}
