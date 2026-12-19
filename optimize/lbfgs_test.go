package optimize_test

import (
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/cwbudde/algo-linalg"
	"github.com/cwbudde/algo-linalg/optimize"
)

// rosenbrock is the extended Rosenbrock function of Moré, Garbow and Hillstrom
// (1981), problem 21: a sum of independent two-dimensional Rosenbrock valleys
// over the pairs (x[0], x[1]), (x[2], x[3]), … Its only minimum is 0 at
// (1, …, 1). len(x) must be even.
func rosenbrock(x, grad []float64) float64 {
	value := 0.0

	for i := 0; i < len(x); i += 2 {
		first := 1 - x[i]
		second := x[i+1] - x[i]*x[i]

		grad[i] = -2*first - 400*x[i]*second
		grad[i+1] = 200 * second

		value += first*first + 100*second*second
	}

	return value
}

// rosenbrockStart is the standard starting point (−1.2, 1, −1.2, 1, …).
func rosenbrockStart(n int) []float64 {
	x := make([]float64, n)
	for i := 0; i < n; i += 2 {
		x[i], x[i+1] = -1.2, 1
	}

	return x
}

func TestLBFGSSolvesRosenbrock(t *testing.T) {
	for _, n := range []int{2, 10, 100} {
		x := rosenbrockStart(n)

		result, err := optimize.LBFGS(rosenbrock, x, optimize.LBFGSOptions{})
		if err != nil {
			t.Fatalf("n=%d: LBFGS() = %v", n, err)
		}

		if result.Status != optimize.StatusGradientTolerance {
			t.Errorf("n=%d: status %v, want %v", n, result.Status, optimize.StatusGradientTolerance)
		}

		worst := 0.0
		for _, v := range x {
			worst = max(worst, math.Abs(v-1))
		}

		if worst > 1e-7 {
			t.Errorf("n=%d: largest distance from the minimum %.3g, want < 1e-7", n, worst)
		}

		if result.Value > 1e-14 || result.GradientNorm > 1e-8 {
			t.Errorf("n=%d: value %.3g, gradient norm %.3g", n, result.Value, result.GradientNorm)
		}

		if result.Iterations < 5 || result.Iterations > 100 || result.Evaluations < result.Iterations {
			t.Errorf("n=%d: %d iterations and %d evaluations are implausible", n, result.Iterations, result.Evaluations)
		}

		t.Logf("n=%d: %d iterations, %d evaluations, f=%.3g, ‖g‖∞=%.3g, max|x−1|=%.3g",
			n, result.Iterations, result.Evaluations, result.Value, result.GradientNorm, worst)
	}
}

// TestLBFGSSolvesAConvexQuadratic minimises ½xᵀAx − bᵀx, whose minimum solves
// A·x = b, and compares with the Cholesky solution.
func TestLBFGSSolvesAConvexQuadratic(t *testing.T) {
	const n = 30

	rng := rand.New(rand.NewPCG(3, 4))

	m := make([]float64, n*n)
	for i := range m {
		m[i] = 2*rng.Float64() - 1
	}

	a := make([]float64, n*n)

	for i := range n {
		for j := range n {
			for k := range n {
				a[i*n+j] += m[k*n+i] * m[k*n+j]
			}
		}

		a[i*n+i] += 1
	}

	b := make([]float64, n)
	for i := range b {
		b[i] = 2*rng.Float64() - 1
	}

	objective := func(x, grad []float64) float64 {
		value := 0.0

		for i := range n {
			sum := 0.0
			for j := range n {
				sum += a[i*n+j] * x[j]
			}

			grad[i] = sum - b[i]
			value += x[i] * (0.5*sum - b[i])
		}

		return value
	}

	x := make([]float64, n)

	result, err := optimize.LBFGS(objective, x, optimize.LBFGSOptions{GradientTolerance: 1e-10})
	if err != nil {
		t.Fatalf("LBFGS() = %v", err)
	}

	if result.Status != optimize.StatusGradientTolerance {
		t.Errorf("status %v, want %v", result.Status, optimize.StatusGradientTolerance)
	}

	want := slices.Clone(b)
	factor := slices.Clone(a)

	if err := linalg.Cholesky(factor, n); err != nil {
		t.Fatal(err)
	}

	if err := linalg.CholeskySolve(factor, n, want, 1); err != nil {
		t.Fatal(err)
	}

	worst := 0.0
	for i := range n {
		worst = max(worst, math.Abs(x[i]-want[i]))
	}

	if worst > 1e-9 {
		t.Errorf("largest distance from the Cholesky solution %.3g, want < 1e-9", worst)
	}

	t.Logf("%d iterations, %d evaluations, max|x−x*|=%.3g", result.Iterations, result.Evaluations, worst)
}

// TestLBFGSStopsAtOptimum covers the gradient test on entry: at the solution
// there is nothing to do.
func TestLBFGSStopsAtOptimum(t *testing.T) {
	x := []float64{1, 1}

	result, err := optimize.LBFGS(rosenbrock, x, optimize.LBFGSOptions{})
	if err != nil {
		t.Fatal(err)
	}

	if result.Iterations != 0 || result.Evaluations != 1 || result.Status != optimize.StatusGradientTolerance {
		t.Errorf("got %+v, want no iteration, one evaluation and %v", result, optimize.StatusGradientTolerance)
	}

	if x[0] != 1 || x[1] != 1 {
		t.Errorf("x = %v, want it untouched", x)
	}
}

// TestLBFGSSurvivesANonFiniteObjective surrounds the starting point with NaN.
// No step can be accepted, and the search must give up after a bounded number
// of evaluations with the starting point intact.
func TestLBFGSSurvivesANonFiniteObjective(t *testing.T) {
	for name, bad := range map[string]float64{"NaN": math.NaN(), "+Inf": math.Inf(1), "-Inf": math.Inf(-1)} {
		calls := 0

		objective := func(x, grad []float64) float64 {
			calls++
			grad[0] = 1

			if x[0] != 0 {
				return bad
			}

			return 0
		}

		x := []float64{0}

		result, err := optimize.LBFGS(objective, x, optimize.LBFGSOptions{})
		if err != nil {
			t.Fatalf("%s: LBFGS() = %v", name, err)
		}

		if result.Status != optimize.StatusNoProgress || result.Iterations != 0 {
			t.Errorf("%s: got %+v, want %v without an iteration", name, result, optimize.StatusNoProgress)
		}

		if x[0] != 0 || result.Value != 0 {
			t.Errorf("%s: x = %v, f = %v, want the starting point", name, x[0], result.Value)
		}

		if calls > 200 || calls != result.Evaluations {
			t.Errorf("%s: %d calls, %d reported", name, calls, result.Evaluations)
		}
	}
}

// TestLBFGSStopsAtAWallOfNaN descends f(x) = −x, which is defined only up to
// x = 2. The iterate must come to rest at a finite point inside the domain.
func TestLBFGSStopsAtAWallOfNaN(t *testing.T) {
	calls := 0

	objective := func(x, grad []float64) float64 {
		calls++
		grad[0] = -1

		if x[0] > 2 {
			grad[0] = math.NaN()

			return math.NaN()
		}

		return -x[0]
	}

	x := []float64{0}

	result, err := optimize.LBFGS(objective, x, optimize.LBFGSOptions{})
	if err != nil {
		t.Fatalf("LBFGS() = %v", err)
	}

	if result.Status != optimize.StatusNoProgress {
		t.Errorf("status %v, want %v", result.Status, optimize.StatusNoProgress)
	}

	if !(x[0] > 1.9 && x[0] <= 2) || result.Value != -x[0] {
		t.Errorf("x = %v, f = %v, want a point just inside the wall at 2", x[0], result.Value)
	}

	if calls > 2000 {
		t.Errorf("%d evaluations", calls)
	}

	t.Logf("came to rest at x=%v after %d iterations and %d evaluations", x[0], result.Iterations, calls)
}

// TestLBFGSCrossesARegionWithoutValues minimises Σ(xᵢ − ln xᵢ), which is NaN
// for a negative coordinate. Steps that leave the domain are cut back, and the
// minimum at (1, 1, 1) is still found.
func TestLBFGSCrossesARegionWithoutValues(t *testing.T) {
	rejected := 0

	objective := func(x, grad []float64) float64 {
		value := 0.0

		for i, v := range x {
			value += v - math.Log(v)
			grad[i] = 1 - 1/v
		}

		if math.IsNaN(value) {
			rejected++
		}

		return value
	}

	x := []float64{1e-3, 2, 50}

	result, err := optimize.LBFGS(objective, x, optimize.LBFGSOptions{})
	if err != nil {
		t.Fatalf("LBFGS() = %v", err)
	}

	if !result.Status.Converged() {
		t.Errorf("status %v, want a converged one", result.Status)
	}

	for i, v := range x {
		if math.Abs(v-1) > 1e-6 {
			t.Errorf("x[%d] = %v, want 1", i, v)
		}
	}

	t.Logf("%d iterations, %d evaluations, %d of them outside the domain",
		result.Iterations, result.Evaluations, rejected)
}

// TestLBFGSHandlesAFlatMinimum minimises a quartic, whose Hessian vanishes at
// the minimum: the curvature pairs degrade and the method must still descend
// until the gradient test is met. With the gradient 4·d³, a tolerance τ on
// ‖g‖∞ bounds the distance d from the minimum by ∛(τ/4), and that bound is
// what the test measures against: 1.4e-3 under the default tolerance, 6.3e-5
// under 1e-12.
func TestLBFGSHandlesAFlatMinimum(t *testing.T) {
	objective := func(x, grad []float64) float64 {
		value := 0.0

		for i, v := range x {
			d := v - float64(i)
			value += d * d * d * d
			grad[i] = 4 * d * d * d
		}

		return value
	}

	for _, tolerance := range []float64{1e-8, 1e-12} {
		x := []float64{-8, 9, -3}

		result, err := optimize.LBFGS(objective, x, optimize.LBFGSOptions{GradientTolerance: tolerance})
		if err != nil {
			t.Fatalf("tolerance %g: LBFGS() = %v", tolerance, err)
		}

		if result.Status != optimize.StatusGradientTolerance || result.GradientNorm > tolerance {
			t.Errorf("tolerance %g: status %v with ‖g‖∞ = %.3g, want %v",
				tolerance, result.Status, result.GradientNorm, optimize.StatusGradientTolerance)
		}

		limit := math.Cbrt(tolerance / 4)
		worst := 0.0

		for i, v := range x {
			worst = max(worst, math.Abs(v-float64(i)))
		}

		if worst > limit {
			t.Errorf("tolerance %g: largest distance from the minimum %.3g, want at most %.3g", tolerance, worst, limit)
		}

		if result.Iterations > 200 {
			t.Errorf("tolerance %g: %d iterations", tolerance, result.Iterations)
		}

		t.Logf("tolerance %g: %d iterations, %d evaluations, status %v, max|x−x*|=%.3g (bound %.3g)",
			tolerance, result.Iterations, result.Evaluations, result.Status, worst, limit)
	}
}

// TestLBFGSConvergesBelowTheResolutionOfTheValue adds a large constant to a
// quadratic. Near the minimum a step then changes the value by less than its
// rounding error, and only the slope can tell that the step descends. The
// gradient must still reach its tolerance, and the final value must not lie
// above the lowest one seen by more than the documented slack.
func TestLBFGSConvergesBelowTheResolutionOfTheValue(t *testing.T) {
	const offset = 1e6

	lowest := math.Inf(1)

	objective := func(x, grad []float64) float64 {
		value := offset

		for i, v := range x {
			weight := float64(1 + 10*i)
			d := v - float64(i)
			value += 0.5 * weight * d * d
			grad[i] = weight * d
		}

		lowest = min(lowest, value)

		return value
	}

	x := make([]float64, 12)

	result, err := optimize.LBFGS(objective, x, optimize.LBFGSOptions{GradientTolerance: 1e-9})
	if err != nil {
		t.Fatalf("LBFGS() = %v", err)
	}

	if result.Status != optimize.StatusGradientTolerance {
		t.Errorf("status %v, want %v", result.Status, optimize.StatusGradientTolerance)
	}

	for i, v := range x {
		if math.Abs(v-float64(i)) > 1e-9 {
			t.Errorf("x[%d] = %v, want %d", i, v, i)
		}
	}

	if result.Value > lowest+1e-10*math.Abs(lowest) {
		t.Errorf("final value %v exceeds the lowest one, %v, by more than the slack", result.Value, lowest)
	}

	t.Logf("%d iterations, %d evaluations, ‖g‖∞=%.3g, value − offset = %.3g",
		result.Iterations, result.Evaluations, result.GradientNorm, result.Value-offset)
}

// illConditioned returns offset + ½·Σ wᵢ·(xᵢ − 1)² in n variables, with the
// weights wᵢ spread geometrically over [1, cond]. Its minimum value is offset,
// at (1, …, 1), and the condition number of its Hessian is cond.
func illConditioned(n int, cond, offset float64) optimize.Objective {
	weights := make([]float64, n)
	for i := range weights {
		weights[i] = math.Pow(cond, float64(i)/float64(n-1))
	}

	return func(x, grad []float64) float64 {
		value := offset

		for i, v := range x {
			d := v - 1
			value += 0.5 * weights[i] * d * d
			grad[i] = weights[i] * d
		}

		return value
	}
}

// TestLBFGSReachesTheToleranceOnAnIllConditionedFunctionWithAnOffset is the
// case in which the value says nothing for most of the run. With a minimum
// value that is not zero, the value reaches its rounding error while the
// gradient is still orders of magnitude above the tolerance, and on an
// ill-conditioned function ‖g‖∞ then goes hundreds of iterations without a
// new smallest value (427 in a row for cond 1e6 with the offset 1e6). The run
// must go on to the tolerance all the same.
func TestLBFGSReachesTheToleranceOnAnIllConditionedFunctionWithAnOffset(t *testing.T) {
	const n = 50

	cases := []struct{ cond, offset float64 }{
		{1e4, 7}, {1e4, 1e6}, {1e4, -1e12}, {1e6, 7}, {1e6, 1e6}, {1e6, -1e12},
	}

	for _, tc := range cases {
		x := make([]float64, n)

		result, err := optimize.LBFGS(illConditioned(n, tc.cond, tc.offset), x, optimize.LBFGSOptions{MaxIterations: 50000})
		if err != nil {
			t.Fatalf("cond %g, offset %g: LBFGS() = %v", tc.cond, tc.offset, err)
		}

		if result.Status != optimize.StatusGradientTolerance {
			t.Errorf("cond %g, offset %g: status %v after %d iterations with ‖g‖∞ = %.3g, want %v",
				tc.cond, tc.offset, result.Status, result.Iterations, result.GradientNorm, optimize.StatusGradientTolerance)
		}

		// ‖g‖∞ ≤ 1e-8 bounds |xᵢ − 1| by 1e-8/wᵢ, which is at most 1e-8.
		worst := 0.0
		for _, v := range x {
			worst = max(worst, math.Abs(v-1))
		}

		if worst > 1e-8 {
			t.Errorf("cond %g, offset %g: largest distance from the minimum %.3g, want at most 1e-8", tc.cond, tc.offset, worst)
		}

		t.Logf("cond %g, offset %g: %d iterations, %d evaluations, ‖g‖∞=%.3g, max|x−1|=%.3g",
			tc.cond, tc.offset, result.Iterations, result.Evaluations, result.GradientNorm, worst)
	}

	// The same run under an iteration limit that ends it first reports the
	// limit, not a lack of progress.
	x := make([]float64, n)

	limited, err := optimize.LBFGS(illConditioned(n, 1e6, 1e6), x, optimize.LBFGSOptions{MaxIterations: 6000})
	if err != nil {
		t.Fatal(err)
	}

	if limited.Status != optimize.StatusMaxIterations || limited.Iterations != 6000 {
		t.Errorf("limit of 6000: status %v after %d iterations, want %v", limited.Status, limited.Iterations, optimize.StatusMaxIterations)
	}
}

// TestLBFGSStopsWhenTheToleranceIsOutOfReach asks for a gradient that the
// function cannot deliver, in two ways. The run must notice that it has
// stopped making progress and end with [optimize.StatusNoProgress] near the
// minimum, long before the iteration limit.
func TestLBFGSStopsWhenTheToleranceIsOutOfReach(t *testing.T) {
	// A gradient with an error of 1e-7 that depends on the last bits of x, as
	// from an inner iteration that is stopped early: no step can remove it.
	noisy := func(x, grad []float64) float64 {
		value := 5.0

		for i, v := range x {
			d := v - 1
			value += d * d

			hash := math.Float64bits(v) * 0x9E3779B97F4A7C15
			grad[i] = 2*d + 1e-7*(float64(hash>>11)/(1<<52)-1)
		}

		return value
	}

	// A minimum at ±√2 in every coordinate, which is not a float64: the
	// gradient 4·x·(x² − 2) is about 1e-15 at the nearest one.
	irrational := func(x, grad []float64) float64 {
		value := 3.0

		for i, v := range x {
			d := v*v - 2
			value += d * d
			grad[i] = 4 * v * d
		}

		return value
	}

	cases := []struct {
		name      string
		objective optimize.Objective
		tolerance float64
		want      float64
		accuracy  float64
	}{
		{"noise of 1e-7 in the gradient", noisy, 1e-12, 1, 1e-6},
		{"minimum between two float64", irrational, 1e-17, math.Sqrt2, 1e-15},
	}

	for _, tc := range cases {
		calls := 0

		objective := func(x, grad []float64) float64 {
			calls++

			return tc.objective(x, grad)
		}

		x := []float64{3, 4, 0.5}

		result, err := optimize.LBFGS(objective, x, optimize.LBFGSOptions{GradientTolerance: tc.tolerance, MaxIterations: 100000})
		if err != nil {
			t.Fatalf("%s: LBFGS() = %v", tc.name, err)
		}

		if result.Status != optimize.StatusNoProgress {
			t.Errorf("%s: status %v, want %v", tc.name, result.Status, optimize.StatusNoProgress)
		}

		worst := 0.0
		for _, v := range x {
			worst = max(worst, math.Abs(math.Abs(v)-tc.want))
		}

		if worst > tc.accuracy {
			t.Errorf("%s: largest distance from the minimum %.3g, want at most %g", tc.name, worst, tc.accuracy)
		}

		if calls > 1000 {
			t.Errorf("%s: %d evaluations before giving up", tc.name, calls)
		}

		t.Logf("%s: %d iterations, %d evaluations, ‖g‖∞=%.3g, max|x−x*|=%.3g",
			tc.name, result.Iterations, calls, result.GradientNorm, worst)
	}
}

// TestLBFGSSurvivesAGradientWhoseSquareOverflows starts where ‖g‖² is beyond
// the range of float64, although the function, the gradient and the minimum
// are all finite. The first direction must be scaled before its slope is
// formed.
func TestLBFGSSurvivesAGradientWhoseSquareOverflows(t *testing.T) {
	const factor = 1e180

	objective := func(x, grad []float64) float64 {
		value := 0.0

		for i, v := range x {
			value += factor * v * v
			grad[i] = 2 * factor * v
		}

		return value
	}

	x := []float64{3, -2}

	result, err := optimize.LBFGS(objective, x, optimize.LBFGSOptions{})
	if err != nil {
		t.Fatalf("LBFGS() = %v", err)
	}

	if result.Status != optimize.StatusGradientTolerance {
		t.Errorf("status %v after %d iterations with ‖g‖∞ = %.3g, want %v",
			result.Status, result.Iterations, result.GradientNorm, optimize.StatusGradientTolerance)
	}

	// ‖g‖∞ ≤ 1e-8 bounds |xᵢ| by 1e-8/(2·factor).
	limit := 1e-8 / (2 * factor)
	if math.Abs(x[0]) > limit || math.Abs(x[1]) > limit {
		t.Errorf("x = %v, want both within %.3g of 0", x, limit)
	}

	t.Logf("%d iterations, %d evaluations, f=%.3g, ‖g‖∞=%.3g", result.Iterations, result.Evaluations, result.Value, result.GradientNorm)
}

// TestLBFGSFunctionToleranceNeedsADescent covers the steps that the slack of
// the line search lets through although the value rises. From 0.2 the first
// step of this function, whose curvature is 4 to the right of the minimum and
// 1 to the left, lands at −0.6, where the value is higher by 0.1: far less
// than the slack of 1e-10 times the offset. Such a step is not a reduction "by
// at most" the function tolerance, and the run must go on to the minimum.
func TestLBFGSFunctionToleranceNeedsADescent(t *testing.T) {
	const offset = 1e10

	objective := func(x, grad []float64) float64 {
		v := x[0]
		if v > 0 {
			grad[0] = 4 * v

			return offset + 2*v*v
		}

		grad[0] = v

		return offset + 0.5*v*v
	}

	x := []float64{0.2}
	start := objective(x, []float64{0})

	result, err := optimize.LBFGS(objective, x, optimize.LBFGSOptions{FunctionTolerance: 1e-15})
	if err != nil {
		t.Fatalf("LBFGS() = %v", err)
	}

	if !result.Status.Converged() {
		t.Errorf("status %v, want a converged one", result.Status)
	}

	if result.Value > start {
		t.Errorf("final value exceeds the starting value by %.3g at x = %v", result.Value-start, x[0])
	}

	// A reduction of at most 1e-15·offset = 1e-5 by a step of this function
	// leaves x within √(2e-5) < 5e-3 of the minimum; the gradient test, if it
	// is the one that ends the run, leaves it far closer.
	if math.Abs(x[0]) > 5e-3 {
		t.Errorf("x = %v, want it within 5e-3 of the minimum at 0", x[0])
	}

	t.Logf("%d iterations, status %v, x=%.3g, f−offset=%.3g", result.Iterations, result.Status, x[0], result.Value-offset)
}

func TestLBFGSRespectsItsLimits(t *testing.T) {
	x := rosenbrockStart(2)

	result, err := optimize.LBFGS(rosenbrock, x, optimize.LBFGSOptions{MaxIterations: 3})
	if err != nil {
		t.Fatal(err)
	}

	if result.Iterations != 3 || result.Status != optimize.StatusMaxIterations {
		t.Errorf("got %+v, want 3 iterations and %v", result, optimize.StatusMaxIterations)
	}

	if result.Status.Converged() {
		t.Error("an exhausted budget must not count as converged")
	}

	// A loose function tolerance stops long before the gradient test.
	x = rosenbrockStart(2)

	loose, err := optimize.LBFGS(rosenbrock, x, optimize.LBFGSOptions{FunctionTolerance: 1e-2})
	if err != nil {
		t.Fatal(err)
	}

	if loose.Status != optimize.StatusFunctionTolerance || !loose.Status.Converged() {
		t.Errorf("status %v, want %v", loose.Status, optimize.StatusFunctionTolerance)
	}

	// With the gradient test disabled the run ends when the line search can
	// no longer improve the value, or the budget is spent.
	x = rosenbrockStart(2)

	open, err := optimize.LBFGS(rosenbrock, x, optimize.LBFGSOptions{GradientTolerance: -1, MaxIterations: 500})
	if err != nil {
		t.Fatal(err)
	}

	// A gradient of exactly zero ends the run whatever the tolerance says.
	if open.Status == optimize.StatusGradientTolerance && open.GradientNorm != 0 {
		t.Errorf("status %v with the gradient test disabled and ‖g‖∞ = %g", open.Status, open.GradientNorm)
	}

	t.Logf("gradient test disabled: %d iterations, %d evaluations, status %v, ‖g‖∞=%g",
		open.Iterations, open.Evaluations, open.Status, open.GradientNorm)

	if math.Abs(x[0]-1) > 1e-6 || math.Abs(x[1]-1) > 1e-6 {
		t.Errorf("x = %v, want (1, 1)", x)
	}

	// One curvature pair is enough to make progress.
	x = rosenbrockStart(2)

	single, err := optimize.LBFGS(rosenbrock, x, optimize.LBFGSOptions{Memory: 1, MaxIterations: 5000})
	if err != nil {
		t.Fatal(err)
	}

	if single.Status != optimize.StatusGradientTolerance {
		t.Errorf("memory 1: status %v after %d iterations", single.Status, single.Iterations)
	}
}

// TestLBFGSAllocatesOncePerCall runs Rosenbrock's function under growing
// iteration limits: the number of allocations must not depend on the number
// of iterations.
func TestLBFGSAllocatesOncePerCall(t *testing.T) {
	var (
		first  float64
		result optimize.LBFGSResult
	)

	for _, limit := range []int{1, 5, 20, 1000} {
		allocations := testing.AllocsPerRun(10, func() {
			x := [2]float64{-1.2, 1}

			result, _ = optimize.LBFGS(rosenbrock, x[:], optimize.LBFGSOptions{MaxIterations: limit})
		})

		if limit == 1 {
			first = allocations
		}

		if allocations != first {
			t.Errorf("%v allocations with a limit of %d iterations, %v with a limit of 1", allocations, limit, first)
		}

		t.Logf("limit %d, %d iterations, status %v, %v allocations", limit, result.Iterations, result.Status, allocations)
	}
}

func TestLBFGSIsDeterministic(t *testing.T) {
	first := rosenbrockStart(10)
	second := rosenbrockStart(10)

	a, err := optimize.LBFGS(rosenbrock, first, optimize.LBFGSOptions{})
	if err != nil {
		t.Fatal(err)
	}

	b, err := optimize.LBFGS(rosenbrock, second, optimize.LBFGSOptions{})
	if err != nil {
		t.Fatal(err)
	}

	if a != b || !slices.Equal(first, second) {
		t.Errorf("two runs differ: %+v and %+v", a, b)
	}
}

func TestLBFGSRejectsBadInput(t *testing.T) {
	nan := math.NaN()

	if _, err := optimize.LBFGS(nil, []float64{1}, optimize.LBFGSOptions{}); !errors.Is(err, optimize.ErrNilFunction) {
		t.Errorf("nil objective: %v, want ErrNilFunction", err)
	}

	if _, err := optimize.LBFGS(rosenbrock, nil, optimize.LBFGSOptions{}); !errors.Is(err, optimize.ErrDimension) {
		t.Errorf("empty x: %v, want ErrDimension", err)
	}

	if !errors.Is(optimize.ErrDimension, linalg.ErrDimension) || !errors.Is(optimize.ErrNonFinite, linalg.ErrNonFinite) {
		t.Error("the sentinel errors of optimize must match those of linalg")
	}

	for _, bad := range []float64{nan, math.Inf(1)} {
		x := []float64{bad, 1}
		if _, err := optimize.LBFGS(rosenbrock, x, optimize.LBFGSOptions{}); !errors.Is(err, optimize.ErrNonFinite) {
			t.Errorf("x[0] = %v: %v, want ErrNonFinite", bad, err)
		}
	}

	badValue := func(_, grad []float64) float64 {
		grad[0] = 1

		return nan
	}

	x := []float64{3}
	if _, err := optimize.LBFGS(badValue, x, optimize.LBFGSOptions{}); !errors.Is(err, optimize.ErrNonFinite) {
		t.Errorf("NaN objective at the start: %v, want ErrNonFinite", err)
	}

	if x[0] != 3 {
		t.Errorf("x = %v after an error, want it untouched", x)
	}

	badGradient := func(_, grad []float64) float64 {
		grad[0] = math.Inf(-1)

		return 1
	}

	if _, err := optimize.LBFGS(badGradient, x, optimize.LBFGSOptions{}); !errors.Is(err, optimize.ErrNonFinite) {
		t.Errorf("infinite gradient at the start: %v, want ErrNonFinite", err)
	}
}

func TestStatusStrings(t *testing.T) {
	want := map[optimize.Status]string{
		optimize.StatusNone:              "none",
		optimize.StatusGradientTolerance: "gradient tolerance reached",
		optimize.StatusFunctionTolerance: "function tolerance reached",
		optimize.StatusStepTolerance:     "step tolerance reached",
		optimize.StatusMaxIterations:     "iteration limit reached",
		optimize.StatusNoProgress:        "no further progress",
		optimize.Status(99):              "Status(99)",
	}

	for status, text := range want {
		if status.String() != text {
			t.Errorf("Status(%d).String() = %q, want %q", int(status), status.String(), text)
		}
	}

	for _, status := range []optimize.Status{optimize.StatusNone, optimize.StatusMaxIterations, optimize.StatusNoProgress} {
		if status.Converged() {
			t.Errorf("%v must not count as converged", status)
		}
	}
}

// TestLBFGSRejectsMemoryThatCannotBeAllocated: the size of the ring buffers,
// Memory·len(x), wraps around or exceeds what a slice can hold.
func TestLBFGSRejectsMemoryThatCannotBeAllocated(t *testing.T) {
	for _, memory := range []int{math.MaxInt, math.MaxInt/2 + 1, math.MaxInt / 2, math.MaxInt / 8} {
		x := []float64{-1.2, 1}

		_, err := optimize.LBFGS(rosenbrock, x, optimize.LBFGSOptions{Memory: memory})
		if !errors.Is(err, optimize.ErrDimension) {
			t.Errorf("Memory %d: error %v, want ErrDimension", memory, err)
		}

		if x[0] != -1.2 || x[1] != 1 {
			t.Errorf("Memory %d: x = %v was changed", memory, x)
		}
	}
}
