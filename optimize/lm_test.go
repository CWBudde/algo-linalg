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

// decayModel is Σ Aₖ·e^(−t/τₖ) + N with the parameters laid out as
// (A₁, τ₁, …, A_K, τ_K, N): the energy decay with K slopes over a noise floor
// that the fit exists for.
type decayModel struct {
	times  []float64
	values []float64
	slopes int
}

func (m decayModel) parameters() int { return 2*m.slopes + 1 }

func (m decayModel) at(x []float64, t float64) float64 {
	value := x[2*m.slopes]
	for k := range m.slopes {
		value += x[2*k] * math.Exp(-t/x[2*k+1])
	}

	return value
}

func (m decayModel) residual(x, r []float64) {
	for i, t := range m.times {
		r[i] = m.at(x, t) - m.values[i]
	}
}

func (m decayModel) jacobian(x, jac []float64) {
	n := m.parameters()

	for i, t := range m.times {
		row := jac[i*n : (i+1)*n]

		for k := range m.slopes {
			amplitude, tau := x[2*k], x[2*k+1]
			decay := math.Exp(-t / tau)

			row[2*k] = decay
			row[2*k+1] = amplitude * decay * t / (tau * tau)
		}

		row[n-1] = 1
	}
}

// newDecay samples the model with the parameters truth at count points spread
// evenly over [0, span] and adds Gaussian noise of standard deviation sigma.
func newDecay(truth []float64, count int, span, sigma float64, seed uint64) decayModel {
	m := decayModel{
		times:  make([]float64, count),
		values: make([]float64, count),
		slopes: (len(truth) - 1) / 2,
	}

	rng := rand.New(rand.NewPCG(seed, 99))

	for i := range count {
		t := span * float64(i) / float64(count-1)
		m.times[i] = t
		m.values[i] = m.at(truth, t) + sigma*rng.NormFloat64()
	}

	return m
}

// standardErrors returns σ·√diag((JᵀJ)⁻¹) at x: the standard deviation that
// linear error propagation predicts for each fitted parameter.
func standardErrors(t *testing.T, m decayModel, x []float64, sigma float64) []float64 {
	t.Helper()

	n := m.parameters()
	rows := len(m.times)
	jac := make([]float64, rows*n)
	m.jacobian(x, jac)

	gram := make([]float64, n*n)

	for i := range n {
		for j := range n {
			for k := range rows {
				gram[i*n+j] += jac[k*n+i] * jac[k*n+j]
			}
		}
	}

	if err := linalg.Cholesky(gram, n); err != nil {
		t.Fatalf("the Gramian of the Jacobian: %v", err)
	}

	out := make([]float64, n)

	for j := range n {
		unit := make([]float64, n)
		unit[j] = 1

		if err := linalg.CholeskySolve(gram, n, unit, 1); err != nil {
			t.Fatal(err)
		}

		out[j] = sigma * math.Sqrt(unit[j])
	}

	return out
}

func TestLevenbergMarquardtRecoversASingleDecay(t *testing.T) {
	truth := []float64{2, 0.3, 0.05}
	model := newDecay(truth, 2000, 1.5, 0, 1)

	for name, jacobian := range map[string]optimize.JacobianFunc{
		"analytic Jacobian":          model.jacobian,
		"finite-difference Jacobian": nil,
	} {
		x := []float64{1, 0.1, 0}

		result, err := optimize.LevenbergMarquardt(model.residual, jacobian, x, len(model.times), optimize.LMOptions{})
		if err != nil {
			t.Fatalf("%s: LevenbergMarquardt() = %v", name, err)
		}

		if !result.Status.Converged() {
			t.Errorf("%s: status %v, want a converged one", name, result.Status)
		}

		worst := 0.0
		for j, want := range truth {
			worst = max(worst, math.Abs(x[j]-want)/want)
		}

		if worst > 1e-10 {
			t.Errorf("%s: largest relative parameter error %.3g, want < 1e-10", name, worst)
		}

		if result.SumSquares > 1e-20 {
			t.Errorf("%s: sum of squares %.3g, want < 1e-20", name, result.SumSquares)
		}

		t.Logf("%s: %d iterations, %d residual and %d Jacobian evaluations, status %v, max relative error %.3g, Σr²=%.3g",
			name, result.Iterations, result.Evaluations, result.JacobianEvaluations, result.Status, worst, result.SumSquares)
	}
}

// TestLevenbergMarquardtMatchesTheStatisticalError fits noisy samples. The
// estimate cannot be closer to the truth than the noise allows, and should not
// be much further away: each parameter must lie within four of the standard
// errors that linear error propagation predicts.
func TestLevenbergMarquardtMatchesTheStatisticalError(t *testing.T) {
	const sigma = 0.01

	cases := []struct {
		name  string
		truth []float64
		start []float64
		count int
		span  float64
	}{
		{"one slope", []float64{2, 0.3, 0.05}, []float64{1, 0.1, 0}, 2000, 1.5},
		{"two slopes", []float64{1, 0.1, 0.3, 0.5, 0.01}, []float64{0.8, 0.07, 0.5, 0.7, 0}, 4000, 2.5},
	}

	for _, tc := range cases {
		for seed := range uint64(5) {
			model := newDecay(tc.truth, tc.count, tc.span, sigma, 10+seed)
			x := slices.Clone(tc.start)

			result, err := optimize.LevenbergMarquardt(model.residual, model.jacobian, x, tc.count, optimize.LMOptions{})
			if err != nil {
				t.Fatalf("%s seed %d: LevenbergMarquardt() = %v", tc.name, seed, err)
			}

			if !result.Status.Converged() {
				t.Errorf("%s seed %d: status %v, want a converged one", tc.name, seed, result.Status)
			}

			// The minimiser fits the noisy samples at least as well as the
			// truth does, and the residual has the size of the noise.
			atTruth := make([]float64, tc.count)
			model.residual(tc.truth, atTruth)

			truthSquares := 0.0
			for _, r := range atTruth {
				truthSquares += r * r
			}

			if result.SumSquares > truthSquares {
				t.Errorf("%s seed %d: Σr² = %v at the fit, %v at the truth", tc.name, seed, result.SumSquares, truthSquares)
			}

			deviation := math.Sqrt(result.SumSquares / float64(tc.count-len(x)))
			if math.Abs(deviation-sigma) > 0.1*sigma {
				t.Errorf("%s seed %d: residual standard deviation %v, want about %v", tc.name, seed, deviation, sigma)
			}

			errs := standardErrors(t, model, tc.truth, sigma)
			worst := 0.0

			for j, want := range tc.truth {
				ratio := math.Abs(x[j]-want) / errs[j]
				worst = max(worst, ratio)

				if ratio > 4 {
					t.Errorf("%s seed %d: parameter %d = %v, truth %v, %.2f standard errors (%.3g) away",
						tc.name, seed, j, x[j], want, ratio, errs[j])
				}
			}

			t.Logf("%s seed %d: %d iterations, status %v, worst deviation %.2f standard errors, s=%.4g",
				tc.name, seed, result.Iterations, result.Status, worst, deviation)
		}
	}
}

func TestLevenbergMarquardtRecoversTwoDecays(t *testing.T) {
	truth := []float64{1, 0.1, 0.3, 0.5, 0.01}
	model := newDecay(truth, 4000, 2.5, 0, 1)

	for name, jacobian := range map[string]optimize.JacobianFunc{
		"analytic Jacobian":          model.jacobian,
		"finite-difference Jacobian": nil,
	} {
		x := []float64{0.8, 0.07, 0.5, 0.7, 0}

		result, err := optimize.LevenbergMarquardt(model.residual, jacobian, x, len(model.times), optimize.LMOptions{})
		if err != nil {
			t.Fatalf("%s: LevenbergMarquardt() = %v", name, err)
		}

		if !result.Status.Converged() {
			t.Errorf("%s: status %v, want a converged one", name, result.Status)
		}

		worst := 0.0
		for j, want := range truth {
			worst = max(worst, math.Abs(x[j]-want)/want)
		}

		if worst > 1e-9 {
			t.Errorf("%s: largest relative parameter error %.3g, want < 1e-9", name, worst)
		}

		t.Logf("%s: %d iterations, %d residual and %d Jacobian evaluations, status %v, max relative error %.3g, Σr²=%.3g",
			name, result.Iterations, result.Evaluations, result.JacobianEvaluations, result.Status, worst, result.SumSquares)
	}
}

// TestLevenbergMarquardtSolvesALinearProblem fits a straight line, for which
// the Gauss–Newton step is exact; the answer must agree with the QR solution.
func TestLevenbergMarquardtSolvesALinearProblem(t *testing.T) {
	const m = 12

	a := make([]float64, m*2)
	b := make([]float64, m)

	for i := range m {
		a[i*2] = 1
		a[i*2+1] = float64(i)
		b[i] = 3 - 0.5*float64(i) + 0.1*math.Sin(float64(7*i))
	}

	want, err := linalg.SolveLeastSquares(a, m, 2, b)
	if err != nil {
		t.Fatal(err)
	}

	residual := func(x, r []float64) {
		for i := range m {
			r[i] = a[i*2]*x[0] + a[i*2+1]*x[1] - b[i]
		}
	}

	jacobian := func(_, jac []float64) { copy(jac, a) }

	x := []float64{0, 0}

	result, err := optimize.LevenbergMarquardt(residual, jacobian, x, m, optimize.LMOptions{})
	if err != nil {
		t.Fatalf("LevenbergMarquardt() = %v", err)
	}

	if !result.Status.Converged() {
		t.Errorf("status %v, want a converged one", result.Status)
	}

	for j := range x {
		if math.Abs(x[j]-want[j]) > 1e-10 {
			t.Errorf("x[%d] = %v, want %v", j, x[j], want[j])
		}
	}

	t.Logf("%d iterations, status %v, ‖Jᵀr‖∞=%.3g", result.Iterations, result.Status, result.GradientNorm)
}

// rosenbrockResidual writes Rosenbrock's function as a sum of two squares:
// r = (10·(x₂ − x₁²), 1 − x₁).
func rosenbrockResidual(x, r []float64) {
	r[0] = 10 * (x[1] - x[0]*x[0])
	r[1] = 1 - x[0]
}

func rosenbrockJacobian(x, jac []float64) {
	jac[0], jac[1] = -20*x[0], 10
	jac[2], jac[3] = -1, 0
}

func TestLevenbergMarquardtSolvesRosenbrock(t *testing.T) {
	x := []float64{-1.2, 1}

	result, err := optimize.LevenbergMarquardt(rosenbrockResidual, rosenbrockJacobian, x, 2, optimize.LMOptions{})
	if err != nil {
		t.Fatalf("LevenbergMarquardt() = %v", err)
	}

	if !result.Status.Converged() {
		t.Errorf("status %v, want a converged one", result.Status)
	}

	if math.Abs(x[0]-1) > 1e-10 || math.Abs(x[1]-1) > 1e-10 {
		t.Errorf("x = %v, want (1, 1)", x)
	}

	t.Logf("%d iterations, %d evaluations, status %v, Σr²=%.3g", result.Iterations, result.Evaluations, result.Status, result.SumSquares)
}

func TestLevenbergMarquardtStopsAtASolution(t *testing.T) {
	x := []float64{1, 1}

	result, err := optimize.LevenbergMarquardt(rosenbrockResidual, rosenbrockJacobian, x, 2, optimize.LMOptions{})
	if err != nil {
		t.Fatal(err)
	}

	if result.Iterations != 0 || result.Status != optimize.StatusGradientTolerance || result.SumSquares != 0 {
		t.Errorf("got %+v, want no iteration and %v", result, optimize.StatusGradientTolerance)
	}

	if result.Evaluations != 1 || result.JacobianEvaluations != 1 {
		t.Errorf("got %d residual and %d Jacobian evaluations, want one of each", result.Evaluations, result.JacobianEvaluations)
	}
}

// TestLevenbergMarquardtFailsOnASingularJacobian covers the two ways a
// Jacobian can lose rank. A parameter without any influence leaves a zero
// column, for which no scale exists: that is an error. Two parameters that
// only act through their sum leave two equal columns: the damping keeps the
// step defined, and the fit converges to one of the equally good solutions.
func TestLevenbergMarquardtFailsOnASingularJacobian(t *testing.T) {
	const m = 6

	// r_i = x₀·i − i: x₁ does not enter.
	residual := func(x, r []float64) {
		for i := range m {
			r[i] = (x[0] - 1) * float64(i)
		}
	}

	jacobian := func(_, jac []float64) {
		for i := range m {
			jac[i*2] = float64(i)
			jac[i*2+1] = 0
		}
	}

	for name, jac := range map[string]optimize.JacobianFunc{"analytic": jacobian, "finite differences": nil} {
		x := []float64{3, 5}

		result, err := optimize.LevenbergMarquardt(residual, jac, x, m, optimize.LMOptions{})
		if !errors.Is(err, optimize.ErrSingularJacobian) {
			t.Errorf("%s: LevenbergMarquardt() = %v, want ErrSingularJacobian", name, err)
		}

		if x[0] != 3 || x[1] != 5 {
			t.Errorf("%s: x = %v after the error, want the starting point", name, x)
		}

		if result.Status != optimize.StatusNone || result.Iterations != 0 || math.IsNaN(result.SumSquares) {
			t.Errorf("%s: got %+v, want the state at the start without a status", name, result)
		}
	}

	// The whole Jacobian is zero.
	flat := func(_, r []float64) {
		for i := range r {
			r[i] = 1
		}
	}

	if _, err := optimize.LevenbergMarquardt(flat, nil, []float64{1, 2}, m, optimize.LMOptions{}); !errors.Is(err, optimize.ErrSingularJacobian) {
		t.Errorf("constant residual: %v, want ErrSingularJacobian", err)
	}

	// r_i = (x₀ + x₁)·i − 2i: only the sum is determined.
	redundant := func(x, r []float64) {
		for i := range m {
			r[i] = (x[0] + x[1] - 2) * float64(i)
		}
	}

	x := []float64{3, 5}

	result, err := optimize.LevenbergMarquardt(redundant, nil, x, m, optimize.LMOptions{})
	if err != nil {
		t.Fatalf("redundant parameters: LevenbergMarquardt() = %v", err)
	}

	if !result.Status.Converged() || math.Abs(x[0]+x[1]-2) > 1e-9 {
		t.Errorf("redundant parameters: x = %v (sum %v, want 2), status %v", x, x[0]+x[1], result.Status)
	}

	// The damped step is the shortest one, so both parameters move alike.
	if math.Abs((x[0]-3)-(x[1]-5)) > 1e-6 {
		t.Errorf("redundant parameters: x moved by %v and %v, want equal amounts", x[0]-3, x[1]-5)
	}
}

// TestLevenbergMarquardtRejectsStepsWithoutAValue lets the residual return NaN
// for a negative time constant. Such trial points count as failed steps.
func TestLevenbergMarquardtRejectsStepsWithoutAValue(t *testing.T) {
	truth := []float64{2, 0.3, 0.05}
	model := newDecay(truth, 500, 1.5, 0, 1)
	rejected := 0

	residual := func(x, r []float64) {
		if x[1] <= 0 {
			rejected++

			for i := range r {
				r[i] = math.NaN()
			}

			return
		}

		model.residual(x, r)
	}

	// From this start the first Gauss–Newton steps overshoot to τ < 0.
	x := []float64{0.1, 3, 1}

	result, err := optimize.LevenbergMarquardt(residual, model.jacobian, x, len(model.times), optimize.LMOptions{})
	if err != nil {
		t.Fatalf("LevenbergMarquardt() = %v", err)
	}

	// The test is only worth its name if the iteration did leave the domain.
	if rejected == 0 {
		t.Error("no trial point without a value: the start no longer exercises the rejection")
	}

	if !result.Status.Converged() {
		t.Errorf("status %v, want a converged one", result.Status)
	}

	// Every rejected trial costs an iteration and nothing else.
	if result.Iterations < rejected || result.Iterations > 100 {
		t.Errorf("%d iterations with %d rejected trial points", result.Iterations, rejected)
	}

	worst := 0.0
	for j, want := range truth {
		worst = max(worst, math.Abs(x[j]-want)/want)
	}

	if worst > 1e-9 {
		t.Errorf("largest relative parameter error %.3g, want < 1e-9 (x = %v)", worst, x)
	}

	t.Logf("%d iterations, %d trial points without a value, status %v, max relative error %.3g",
		result.Iterations, rejected, result.Status, worst)
}

// growth is the model x₀·e^(x₁·t) on 101 points of [0, 10], fitted to samples
// of 2·e^(−t). Its columns change by many orders of magnitude with x₁: at
// x₁ = 4 they are 1e17 times as long as at the solution (2, −1).
type growth struct {
	times, values []float64
}

func newGrowth() growth {
	const count = 101

	g := growth{times: make([]float64, count), values: make([]float64, count)}

	for i := range count {
		g.times[i] = 10 * float64(i) / (count - 1)
		g.values[i] = 2 * math.Exp(-g.times[i])
	}

	return g
}

func (g growth) residual(x, r []float64) {
	for i, t := range g.times {
		r[i] = x[0]*math.Exp(x[1]*t) - g.values[i]
	}
}

func (g growth) jacobian(x, jac []float64) {
	for i, t := range g.times {
		e := math.Exp(x[1] * t)
		jac[2*i] = e
		jac[2*i+1] = x[0] * t * e
	}
}

// TestLevenbergMarquardtDoesNotMistakeDampingForConvergence collects the runs
// in which every step is short because the damping is large, not because the
// model has nothing left to offer. None of them may report a met tolerance
// away from a minimum.
func TestLevenbergMarquardtDoesNotMistakeDampingForConvergence(t *testing.T) {
	t.Run("no value anywhere but at the start", func(t *testing.T) {
		residual := func(x, r []float64) {
			if x[0] != 1 || x[1] != 1 {
				r[0], r[1], r[2] = math.NaN(), math.NaN(), math.NaN()

				return
			}

			r[0], r[1], r[2] = 1, 2, 3
		}

		jacobian := func(_, jac []float64) { copy(jac, []float64{1, 0, 0, 1, 1, 1}) }

		x := []float64{1, 1}

		result, err := optimize.LevenbergMarquardt(residual, jacobian, x, 3, optimize.LMOptions{})
		if err != nil {
			t.Fatalf("LevenbergMarquardt() = %v", err)
		}

		if result.Status != optimize.StatusNoProgress {
			t.Errorf("status %v, want %v", result.Status, optimize.StatusNoProgress)
		}

		if x[0] != 1 || x[1] != 1 || result.SumSquares != 14 || result.GradientNorm != 5 {
			t.Errorf("x = %v, Σr² = %v, ‖Jᵀr‖∞ = %v, want the starting point", x, result.SumSquares, result.GradientNorm)
		}

		if result.Iterations > 100 {
			t.Errorf("%d iterations before giving up", result.Iterations)
		}

		t.Logf("%d iterations, status %v", result.Iterations, result.Status)
	})

	t.Run("Jacobian with the wrong sign", func(t *testing.T) {
		wrong := func(x, jac []float64) {
			rosenbrockJacobian(x, jac)

			for i := range jac {
				jac[i] = -jac[i]
			}
		}

		x := []float64{-1.2, 1}

		result, err := optimize.LevenbergMarquardt(rosenbrockResidual, wrong, x, 2, optimize.LMOptions{})
		if err != nil {
			t.Fatalf("LevenbergMarquardt() = %v", err)
		}

		// Every step points uphill, so none is accepted.
		if result.Status != optimize.StatusNoProgress || x[0] != -1.2 || x[1] != 1 {
			t.Errorf("status %v at x = %v, want %v at the starting point", result.Status, x, optimize.StatusNoProgress)
		}

		t.Logf("%d iterations, status %v, ‖Jᵀr‖∞=%.3g", result.Iterations, result.Status, result.GradientNorm)
	})

	t.Run("huge initial damping", func(t *testing.T) {
		truth := []float64{2, 0.3, 0.05}
		model := newDecay(truth, 500, 1.5, 0.01, 1)

		// With a damping of 1e10 the first steps are short but real, and the
		// damping is worked off, a factor of three per step. From 1e20 on the
		// first step is below the rounding of the parameters: no step can be
		// taken at all.
		for _, damping := range []float64{1e10, 1e20, 1e40, math.Inf(1)} {
			x := []float64{1, 0.1, 0}

			result, err := optimize.LevenbergMarquardt(model.residual, model.jacobian, x, len(model.times),
				optimize.LMOptions{InitialDamping: damping})
			if err != nil {
				t.Fatalf("damping %g: LevenbergMarquardt() = %v", damping, err)
			}

			worst := 0.0
			for j, want := range truth {
				worst = max(worst, math.Abs(x[j]-want)/want)
			}

			if damping > 1e10 {
				if result.Status != optimize.StatusNoProgress || x[0] != 1 || x[1] != 0.1 || x[2] != 0 {
					t.Errorf("damping %g: status %v at x = %v, want %v at the starting point", damping, result.Status, x, optimize.StatusNoProgress)
				}
			} else if !result.Status.Converged() || worst > 0.05 {
				// The noise of the samples moves the minimum by a few percent.
				t.Errorf("damping %g: status %v with a relative parameter error of %.3g (x = %v), want convergence to within 0.05",
					damping, result.Status, worst, x)
			}

			t.Logf("damping %g: %d iterations, status %v, max relative error %.3g", damping, result.Iterations, result.Status, worst)
		}
	})

	t.Run("a column that has shrunk", func(t *testing.T) {
		// From (1, 1) the first steps take x₀ to 1e-7, where the column of
		// x₁, x₀·t·e^(x₁·t), is 1e-7 of what it was. In the scaled norm every
		// step that moves x₁ is then short. The fit is still far from done:
		// Σr² = 22.07 there, and 0 at (2, −1).
		model := newGrowth()
		x := []float64{1, 1}

		result, err := optimize.LevenbergMarquardt(model.residual, model.jacobian, x, len(model.times), optimize.LMOptions{})
		if err != nil {
			t.Fatalf("LevenbergMarquardt() = %v", err)
		}

		if !result.Status.Converged() {
			t.Errorf("status %v, want a converged one", result.Status)
		}

		if math.Abs(x[0]-2) > 1e-8 || math.Abs(x[1]+1) > 1e-8 || result.SumSquares > 1e-16 {
			t.Errorf("x = %v with Σr² = %.6g, want (2, −1) with 0", x, result.SumSquares)
		}

		t.Logf("%d iterations, status %v, x = %v, Σr² = %.3g", result.Iterations, result.Status, x, result.SumSquares)
	})
}

// TestLevenbergMarquardtFollowsAColumnThatShrinks starts the growth model at
// (1, 4), where both columns of the Jacobian are 1e17 times as long as they
// are at the solution. A column that is short compared with what it once was
// is not a parameter without influence; the run must get away from the start,
// where Σr² = 9e35, and must not call a point converged that is not a
// minimum.
func TestLevenbergMarquardtFollowsAColumnThatShrinks(t *testing.T) {
	model := newGrowth()
	x := []float64{1, 4}

	result, err := optimize.LevenbergMarquardt(model.residual, model.jacobian, x, len(model.times), optimize.LMOptions{})
	if err != nil {
		t.Fatalf("LevenbergMarquardt() = %v", err)
	}

	// With x₀ = 0 the model is zero and Σr² = Σy² = 22.07: any progress worth
	// the name gets at least there.
	if result.SumSquares > 22.1 {
		t.Errorf("Σr² = %.6g at x = %v, want at most 22.1", result.SumSquares, x)
	}

	if result.Status.Converged() && result.SumSquares > 1e-16 {
		t.Errorf("status %v with Σr² = %.6g at x = %v, which is not a minimum", result.Status, result.SumSquares, x)
	}

	t.Logf("%d iterations, status %v, x = %v, Σr² = %.6g, ‖Jᵀr‖∞ = %.3g",
		result.Iterations, result.Status, x, result.SumSquares, result.GradientNorm)
}

// TestLevenbergMarquardtDifferencesFromASmallStart starts the noise floor of
// a decay at values at and far below its truth of 1e-6. The step of the
// central differences is 6e-6 times the larger of the parameter and its
// typical size, which by default is the starting value. A start that says
// nothing about the size of the parameter therefore needs the typical size:
// with a step of 6e-6·1e-18 the differences are rounding noise, although the
// column is all ones.
func TestLevenbergMarquardtDifferencesFromASmallStart(t *testing.T) {
	truth := []float64{2, 0.3, 1e-6}
	model := newDecay(truth, 2000, 1.5, 0, 1)

	cases := []struct {
		floor   float64
		typical []float64
	}{
		{0, nil},
		{1e-3, nil},
		{1e-6, nil},
		{1e-9, nil},
		{1e-12, []float64{0, 0, 1e-6}},
		{1e-15, []float64{0, 0, 1e-6}},
		{1e-18, []float64{0, 0, 1e-6}},
		{1e-30, []float64{0, 0, 1e-6}},
		{-1e-18, []float64{0, 0, 1e-6}},
		{1e-18, []float64{0, 0, 1}},
	}

	for _, tc := range cases {
		x := []float64{1, 0.1, tc.floor}

		result, err := optimize.LevenbergMarquardt(model.residual, nil, x, len(model.times), optimize.LMOptions{TypicalSize: tc.typical})
		if err != nil {
			t.Errorf("start N = %g, typical %v: LevenbergMarquardt() = %v", tc.floor, tc.typical, err)

			continue
		}

		if !result.Status.Converged() || result.Iterations > 8 {
			t.Errorf("start N = %g, typical %v: status %v after %d iterations, want convergence within 8",
				tc.floor, tc.typical, result.Status, result.Iterations)
		}

		// The floor is a millionth of the amplitude, so its error is measured
		// against the amplitude like that of the other two.
		worst := 0.0
		for j, want := range truth {
			worst = max(worst, math.Abs(x[j]-want)/truth[0])
		}

		if worst > 1e-12 {
			t.Errorf("start N = %g, typical %v: largest parameter error %.3g of the amplitude, want < 1e-12 (x = %v)",
				tc.floor, tc.typical, worst, x)
		}

		t.Logf("start N = %g, typical %v: %d iterations, %d evaluations, status %v, max error %.3g of the amplitude",
			tc.floor, tc.typical, result.Iterations, result.Evaluations, result.Status, worst)
	}

	// Without the typical size the column of such a start is zero, and the
	// call says so.
	for _, floor := range []float64{1e-18, 1e-30} {
		x := []float64{1, 0.1, floor}

		if _, err := optimize.LevenbergMarquardt(model.residual, nil, x, len(model.times), optimize.LMOptions{}); !errors.Is(err, optimize.ErrSingularJacobian) {
			t.Errorf("start N = %g without a typical size: %v, want ErrSingularJacobian", floor, err)
		}
	}
}

// TestLevenbergMarquardtTypicalSize fits A·e^(−k·t) with t in seconds up to
// 1e9, so that k is of the order 1e-9, from k = 0. The default difference
// step for a parameter at zero, 6e-6, is a million times the size of k and
// puts e^(∓6e-6·t) at infinity; the typical size of the parameter gives the
// step its scale.
func TestLevenbergMarquardtTypicalSize(t *testing.T) {
	const count = 200

	truth := []float64{3, 2e-9}
	times := make([]float64, count)
	values := make([]float64, count)

	for i := range count {
		times[i] = 1e9 * float64(i) / (count - 1)
		values[i] = truth[0] * math.Exp(-truth[1]*times[i])
	}

	residual := func(x, r []float64) {
		for i, s := range times {
			r[i] = x[0]*math.Exp(-x[1]*s) - values[i]
		}
	}

	x := []float64{1, 0}

	if _, err := optimize.LevenbergMarquardt(residual, nil, x, count, optimize.LMOptions{}); !errors.Is(err, optimize.ErrNonFinite) {
		t.Errorf("without a typical size: %v, want ErrNonFinite from the differences", err)
	}

	result, err := optimize.LevenbergMarquardt(residual, nil, x, count, optimize.LMOptions{TypicalSize: []float64{1, 1e-9}})
	if err != nil {
		t.Fatalf("LevenbergMarquardt() = %v", err)
	}

	worst := 0.0
	for j, want := range truth {
		worst = max(worst, math.Abs(x[j]-want)/want)
	}

	if !result.Status.Converged() || worst > 1e-9 {
		t.Errorf("status %v, largest relative parameter error %.3g, want < 1e-9 (x = %v)", result.Status, worst, x)
	}

	t.Logf("%d iterations, status %v, max relative error %.3g", result.Iterations, result.Status, worst)

	// An entry that is zero or negative selects the default, which is 1 for
	// a start at zero, so this is the failing run again.
	x = []float64{1, 0}

	if _, err := optimize.LevenbergMarquardt(residual, nil, x, count, optimize.LMOptions{TypicalSize: []float64{0, -1}}); !errors.Is(err, optimize.ErrNonFinite) {
		t.Errorf("typical sizes 0 and −1: %v, want ErrNonFinite from the differences", err)
	}

	bad := map[string]struct {
		typical []float64
		want    error
	}{
		"too short":    {[]float64{1}, optimize.ErrDimension},
		"too long":     {[]float64{1, 1, 1}, optimize.ErrDimension},
		"NaN entry":    {[]float64{1, math.NaN()}, optimize.ErrNonFinite},
		"infinite one": {[]float64{math.Inf(1), 1e-9}, optimize.ErrNonFinite},
	}

	for name, tc := range bad {
		x = []float64{1, 0}

		// The check does not depend on whether the differences are used.
		for _, jacobian := range []optimize.JacobianFunc{nil, func(_, jac []float64) { clear(jac) }} {
			if _, err := optimize.LevenbergMarquardt(residual, jacobian, x, count, optimize.LMOptions{TypicalSize: tc.typical}); !errors.Is(err, tc.want) {
				t.Errorf("%s: %v, want %v", name, err, tc.want)
			}
		}

		if x[0] != 1 || x[1] != 0 {
			t.Errorf("%s: x = %v after the error, want it untouched", name, x)
		}
	}
}

// TestLevenbergMarquardtAllocatesOncePerCall runs BoxBOD from its first start,
// where trial points are rejected for a residual without a value and for a
// vanished column, under growing iteration limits. The number of allocations
// must not depend on the number of iterations.
func TestLevenbergMarquardtAllocatesOncePerCall(t *testing.T) {
	problem := nistProblems[2]
	if problem.name != "BoxBOD" {
		t.Fatalf("problem %q, want BoxBOD", problem.name)
	}

	residual := func(b, r []float64) {
		for i, x := range problem.x {
			r[i] = problem.model(b, x) - problem.y[i]
		}
	}

	analytic := func(b, jac []float64) {
		for i, x := range problem.x {
			problem.gradient(b, x, jac[i*2:(i+1)*2])
		}
	}

	for name, jacobian := range map[string]optimize.JacobianFunc{"analytic": analytic, "differences": nil} {
		var (
			first  float64
			result optimize.LMResult
		)

		for _, limit := range []int{1, 2, 3, 5, 10, 20, 1000} {
			allocations := testing.AllocsPerRun(10, func() {
				b := [2]float64{1, 1}

				result, _ = optimize.LevenbergMarquardt(residual, jacobian, b[:], len(problem.x), optimize.LMOptions{MaxIterations: limit})
			})

			if limit == 1 {
				first = allocations
			}

			if allocations != first {
				t.Errorf("%s: %v allocations with a limit of %d iterations, %v with a limit of 1", name, allocations, limit, first)
			}

			t.Logf("%s: limit %d, %d iterations, status %v, %v allocations", name, limit, result.Iterations, result.Status, allocations)
		}
	}
}

// TestLevenbergMarquardtRejectedFactorisationsDoNotAllocate: two identical
// columns and next to no damping make the damped system rank deficient, so
// every iteration up to the limit is a rejected one.
func TestLevenbergMarquardtRejectedFactorisationsDoNotAllocate(t *testing.T) {
	residual := func(x, r []float64) {
		r[0] = x[0] + x[1] - 3
		r[1] = 2*(x[0]+x[1]) - 5
	}

	jacobian := func(_, jac []float64) {
		jac[0], jac[1] = 1, 1
		jac[2], jac[3] = 2, 2
	}

	first := 0.0

	for _, limit := range []int{1, 2, 3, 8} {
		var result optimize.LMResult

		allocations := testing.AllocsPerRun(10, func() {
			x := [2]float64{0, 0}

			result, _ = optimize.LevenbergMarquardt(residual, jacobian, x[:], 2,
				optimize.LMOptions{InitialDamping: 1e-40, MaxIterations: limit})
		})

		// One evaluation means that no trial got past the factorisation.
		if result.Iterations != limit || result.Evaluations != 1 {
			t.Fatalf("limit %d: %d iterations and %d evaluations, want only rejected factorisations",
				limit, result.Iterations, result.Evaluations)
		}

		if limit == 1 {
			first = allocations
		}

		if allocations != first {
			t.Errorf("%v allocations with a limit of %d iterations, %v with a limit of 1", allocations, limit, first)
		}
	}
}

func TestLevenbergMarquardtRespectsItsLimits(t *testing.T) {
	x := []float64{-1.2, 1}

	result, err := optimize.LevenbergMarquardt(rosenbrockResidual, rosenbrockJacobian, x, 2, optimize.LMOptions{MaxIterations: 3})
	if err != nil {
		t.Fatal(err)
	}

	if result.Iterations != 3 || result.Status != optimize.StatusMaxIterations {
		t.Errorf("got %+v, want 3 iterations and %v", result, optimize.StatusMaxIterations)
	}

	// Loose tolerances stop early, each with its own status.
	truth := []float64{2, 0.3, 0.05}
	model := newDecay(truth, 500, 1.5, 0.01, 1)

	x = []float64{1, 0.1, 0}

	loose, err := optimize.LevenbergMarquardt(model.residual, model.jacobian, x, len(model.times),
		optimize.LMOptions{GradientTolerance: -1, StepTolerance: -1, FunctionTolerance: 1e-3})
	if err != nil {
		t.Fatal(err)
	}

	if loose.Status != optimize.StatusFunctionTolerance {
		t.Errorf("status %v, want %v", loose.Status, optimize.StatusFunctionTolerance)
	}

	x = []float64{1, 0.1, 0}

	step, err := optimize.LevenbergMarquardt(model.residual, model.jacobian, x, len(model.times),
		optimize.LMOptions{GradientTolerance: -1, FunctionTolerance: -1, StepTolerance: 1e-3})
	if err != nil {
		t.Fatal(err)
	}

	if step.Status != optimize.StatusStepTolerance {
		t.Errorf("status %v, want %v", step.Status, optimize.StatusStepTolerance)
	}

	// With every test disabled the run still ends, because the damping grows
	// without bound once no step improves the fit.
	x = []float64{1, 0.1, 0}

	open, err := optimize.LevenbergMarquardt(model.residual, model.jacobian, x, len(model.times),
		optimize.LMOptions{GradientTolerance: -1, FunctionTolerance: -1, StepTolerance: -1, MaxIterations: 100000})
	if err != nil {
		t.Fatal(err)
	}

	if open.Status != optimize.StatusNoProgress || open.Iterations > 2000 {
		t.Errorf("got %+v, want %v well before the limit", open, optimize.StatusNoProgress)
	}

	for j, want := range truth {
		if math.Abs(x[j]-want) > 0.05*want {
			t.Errorf("parameter %d = %v, want about %v", j, x[j], want)
		}
	}
}

func TestLevenbergMarquardtIsDeterministic(t *testing.T) {
	truth := []float64{1, 0.1, 0.3, 0.5, 0.01}
	model := newDecay(truth, 1000, 2.5, 0.01, 3)

	first := []float64{0.8, 0.07, 0.5, 0.7, 0}
	second := slices.Clone(first)

	a, err := optimize.LevenbergMarquardt(model.residual, nil, first, len(model.times), optimize.LMOptions{})
	if err != nil {
		t.Fatal(err)
	}

	b, err := optimize.LevenbergMarquardt(model.residual, nil, second, len(model.times), optimize.LMOptions{})
	if err != nil {
		t.Fatal(err)
	}

	if a != b || !slices.Equal(first, second) {
		t.Errorf("two runs differ: %+v and %+v", a, b)
	}
}

func TestLevenbergMarquardtRejectsBadInput(t *testing.T) {
	nan := math.NaN()
	options := optimize.LMOptions{}

	if _, err := optimize.LevenbergMarquardt(nil, rosenbrockJacobian, []float64{1, 1}, 2, options); !errors.Is(err, optimize.ErrNilFunction) {
		t.Errorf("nil residual: %v, want ErrNilFunction", err)
	}

	dimension := map[string]struct {
		x []float64
		m int
	}{
		"no parameters":             {nil, 2},
		"fewer residuals than x":    {[]float64{1, 1}, 1},
		"no residuals":              {[]float64{1, 1}, 0},
		"negative residual count":   {[]float64{1, 1}, -3},
		"three parameters, two r's": {[]float64{1, 1, 1}, 2},
	}

	for name, tc := range dimension {
		if _, err := optimize.LevenbergMarquardt(rosenbrockResidual, nil, tc.x, tc.m, options); !errors.Is(err, optimize.ErrDimension) {
			t.Errorf("%s: %v, want ErrDimension", name, err)
		}
	}

	for _, bad := range []float64{nan, math.Inf(-1)} {
		x := []float64{bad, 1}
		if _, err := optimize.LevenbergMarquardt(rosenbrockResidual, rosenbrockJacobian, x, 2, options); !errors.Is(err, optimize.ErrNonFinite) {
			t.Errorf("x[0] = %v: %v, want ErrNonFinite", bad, err)
		}
	}

	badResidual := func(_, r []float64) { r[0], r[1] = 1, nan }

	x := []float64{-1.2, 1}
	if _, err := optimize.LevenbergMarquardt(badResidual, rosenbrockJacobian, x, 2, options); !errors.Is(err, optimize.ErrNonFinite) {
		t.Errorf("NaN residual at the start: %v, want ErrNonFinite", err)
	}

	badJacobian := func(_, jac []float64) { jac[0], jac[1], jac[2], jac[3] = 1, math.Inf(1), 0, 1 }

	if _, err := optimize.LevenbergMarquardt(rosenbrockResidual, badJacobian, x, 2, options); !errors.Is(err, optimize.ErrNonFinite) {
		t.Errorf("infinite Jacobian at the start: %v, want ErrNonFinite", err)
	}

	if x[0] != -1.2 || x[1] != 1 {
		t.Errorf("x = %v after errors, want it untouched", x)
	}
}
