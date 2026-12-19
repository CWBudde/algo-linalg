// Package optimize provides two small minimisers on top of package linalg:
// [LBFGS] for a smooth function of many variables given by its value and
// gradient, and [LevenbergMarquardt] for nonlinear least squares given by a
// residual vector and, optionally, its Jacobian.
//
// Both overwrite the starting point with the result, allocate once per call
// and nothing per iteration, whether a step is accepted or not, use no
// randomness and start no goroutines. A
// function that fails to produce a result returns an error that wraps one of
// [ErrDimension], [ErrNonFinite], [ErrNilFunction] and [ErrSingularJacobian].
// A run that ends is not an error; its result carries a [Status] that names
// the stopping test, and [Status.Converged] tells a met tolerance from a
// limit.
//
// A function value, gradient or residual that is NaN or infinite at a trial
// point means "outside the domain" to both methods: the step is shortened and
// the run goes on. Neither method takes bounds or constraints; a parameter
// that must stay positive is best fitted as its logarithm.
//
// # L-BFGS
//
// [LBFGS] is the limited-memory BFGS method. The search direction comes from
// the two-loop recursion of Nocedal (1980) over the last Memory pairs of step
// and gradient change, started from the scaled identity γ·I with
// γ = sᵀy/yᵀy of the newest pair, the scaling that Liu & Nocedal (1989)
// recommend. The constants of the Wolfe conditions, 1e-4 and 0.9, are theirs
// as well.
//
// The line search is not theirs. Liu & Nocedal use the search of Moré &
// Thuente (published 1994), which interpolates and satisfies the strong Wolfe
// conditions. This package brackets and bisects for the weak Wolfe conditions
// (Wolfe 1969), the scheme that Lewis & Overton (2013) describe: a step that
// fails the sufficient-decrease condition becomes the upper end of the
// bracket, a step that fails only the curvature condition becomes the lower
// end, and the next trial is the midpoint, or twice the step while there is
// no upper end. It needs no derivative of the interpolant, treats a point
// without a finite value simply as too far, and is bounded by 60 evaluations.
//
// Further deviations:
//
//   - Near a minimum the decrease of a step falls below the rounding error of
//     the function value while the gradient is still accurate. The
//     sufficient-decrease condition is then replaced by the approximate Wolfe
//     condition of Hager & Zhang (2005), gₜᵀd ≤ (2c₁−1)·g₀ᵀd, provided the
//     value does not exceed the lowest value found by more than a relative
//     1e-10 (they use 1e-6, relative to the current value). Without it, a
//     function whose minimum value is not zero could not be minimised to a
//     gradient much below the square root of the machine precision. The price
//     is that the result is the lowest point only up to that slack.
//   - A steepest-descent direction is the negative gradient divided by
//     max(1, ‖g‖∞), and its first trial step is 1, where Liu & Nocedal step
//     1/‖g‖₂ along the gradient itself. Dividing the direction, not the
//     step, keeps its slope finite for a gradient whose square overflows.
//   - A direction that is not a descent direction, or whose slope is not
//     finite, and a line search that fails along a quasi-Newton direction,
//     discard the pairs and restart from steepest descent.
//   - When the evaluations of a line search run out, a point that lowers the
//     value is accepted without the curvature condition, and its pair is
//     stored only if sᵀy is positive.
//   - A step that the approximate Wolfe condition lets through although the
//     value rises does not meet FunctionTolerance.
//   - The run ends with [StatusNoProgress] when it has stalled: when the
//     latest half of its iterations, and at least twenty, brought neither a
//     new lowest value nor a new smallest gradient norm. None of the cited
//     papers has such a test; with the approximate Wolfe condition the line
//     search alone does not end a run whose gradient has reached its own
//     rounding error, and such a run would otherwise use up the iteration
//     limit. The rule is a share of the run because no fixed count serves:
//     once the value is at its rounding error, ‖g‖∞ goes long stretches
//     without a new smallest value on an ill-conditioned function, 427
//     iterations in a row at a condition number of 1e6 and about 7000 at
//     1e8, in runs that go on to meet the tolerance. As a share of the run
//     so far those stretches stayed below 0.13 on quadratics with condition
//     numbers from 1e2 to 1e8, and below 0.19 on 200 random convex problems.
//
// # Levenberg–Marquardt
//
// [LevenbergMarquardt] follows the formulation of Marquardt (1963): the step
// δ solves the damped normal equations (JᵀJ + λ·D²)·δ = −Jᵀr with a diagonal
// scaling D. The damping itself goes back to Levenberg (1944). Three parts
// are taken from later work.
//
//   - Scaling, from Moré (1978): Dⱼ is the largest Euclidean norm that column
//     j of the Jacobian has had at an accepted point. The method is then
//     invariant under a change of units of the parameters, and a column that
//     fades does not inflate its own step. Marquardt uses the current norm.
//   - Linear algebra, in the spirit of Moré (1978): the normal equations are
//     not formed. The step is the least-squares solution of the stacked
//     system [J·D⁻¹; √λ·I]·z = [−r; 0] with δ = D⁻¹·z, by the pivoted
//     Householder QR of package linalg. Moré factors J once per Jacobian and
//     updates the factorisation for each λ by Givens rotations; this package
//     factors the stacked matrix afresh for each trial, which is simpler and
//     costs O(m·n²) per trial.
//   - Damping, from Nielsen (1999): with ρ the ratio of the achieved to the
//     predicted reduction of the sum of squares, an accepted step multiplies
//     λ by max(1/3, 1 − (2ρ−1)³), and a rejected step multiplies it by ν,
//     which starts at 2 and doubles with every rejection in a row. A step is
//     accepted when it lowers the sum of squares. This replaces Marquardt's
//     factors of 10 and is not Moré's trust region, in which λ is the root of
//     ‖D·δ(λ)‖ = Δ. λ starts at InitialDamping, relative to D² as in
//     Marquardt, not at Nielsen's τ·max diag(JᵀJ). It is kept above 1e-20
//     times the bound of the next paragraph, and the run ends with
//     [StatusNoProgress] when rejected steps have taken it beyond 1e30.
//
// The stopping tests are those of Moré's MINPACK implementation in substance:
// the cosine of the angle between the residual and the columns of the
// Jacobian, the relative reduction of the sum of squares, achieved and
// predicted, and the length of the step relative to the point in the norm
// ‖D·‖.
//
// They deviate in one respect. Moré tests the trust-region radius and Nielsen
// the damped step, ‖δ‖ ≤ ε₂·(‖x‖ + ε₂), whatever made them small, so that a
// run in which every step fails ends as converged as soon as the damping has
// shortened the step enough: with a residual that has no value around the
// start, or a Jacobian of the wrong sign. Here the step tolerance and the
// function tolerance are met only by a step of the model's own, one for
// which
//
//	λ·Dⱼ² ≤ ‖Jⱼ‖² for every column j, that is, λ ≤ minⱼ (‖Jⱼ‖/Dⱼ)²:
//
// the damping added to each diagonal entry of JᵀJ does not exceed the entry.
// The bound is 1 while every column is as long as it has ever been, and falls
// when a column fades, because Dⱼ does not. A step under more damping is short
// because of the damping. It is taken if it lowers the sum of squares, and λ
// then comes down by Nielsen's rule; it ends the run only through the limit of
// 1e30. The test costs nothing, and is neither Moré's nor Nielsen's.
//
// Further deviations:
//
//   - Without a Jacobian function the Jacobian is formed by central
//     differences, where MINPACK uses forward differences with the relative
//     step ε^(1/2). That costs twice the evaluations and gives about ten
//     correct digits instead of about eight. The step for parameter j is
//     ε^(1/3)·max(|xⱼ|, typicalⱼ) ≈ 6e-6·max(|xⱼ|, typicalⱼ), the rule of
//     Dennis & Schnabel (1983) for a central difference, with their typical
//     size of the parameter from [LMOptions.TypicalSize]. The maximum is what
//     keeps the step from collapsing when a parameter passes through zero.
//     Where they leave the typical size to the caller with a default of 1,
//     the default here is the magnitude of the starting value, and 1 only
//     for a start at zero: with 1 for all, a parameter of the order 1e-5 on
//     which the residual depends nonlinearly gets a step of more than half
//     its size, and of 29 NIST StRD problems run from both starts 4 more
//     runs end away from the certified values. The price is a start such as
//     1e-18 that stands for "nearly zero": its step is below the rounding of
//     the residuals, and the caller has to state the typical size.
//
//   - A column of the Jacobian that is zero, or has fallen below 2⁻⁵² of its
//     norm at the current point, means that its parameter has lost its
//     influence on the residuals. At the starting point a zero column is
//     [ErrSingularJacobian]. Later either rejects the trial point like a
//     residual that is not finite, which keeps the iteration off the
//     plateaus where an exponential has underflowed. The comparison is with
//     the current point, not with the largest norm of the run, so that a
//     column may fade by any factor over several steps. MINPACK replaces the
//     scale of a zero column by 1 and goes on.
//
//   - Close to a minimum where the residual does not vanish, the reduction of
//     a step falls below the rounding error of the sum of squares while the
//     gradient Jᵀr is still accurate. A trial point whose sum of squares is
//     within a relative 1e-10 of the lowest so far is then accepted if the
//     step is the model's own and the residual is more nearly orthogonal to
//     the columns of the Jacobian there than at the current point, and the
//     damping is left as it is. This is the counterpart of the approximate
//     Wolfe condition above; none of the cited papers has it. Without it
//     such a fit stalls at seven to nine digits of the parameters. The price
//     is the same: the result has the lowest sum of squares only up to that
//     slack.
//
// Three limits are worth knowing. A rank-deficient Jacobian without a zero
// column, as from two parameters that act only through their sum, is not
// detected: the damping keeps the step defined, the run converges, and the
// result is one of infinitely many equally good points. The default
// tolerances are not the limit of the arithmetic: on an ill-conditioned fit
// they leave the parameters with about eight correct digits, and tighter
// values of GradientTolerance and StepTolerance buy the rest. And a start at
// which a column of the Jacobian is many orders of magnitude longer than at
// the minimum is expensive or worse: the scale D remembers the long column,
// λ is relative to D², and each accepted step lowers λ by a factor of three
// at most. Where the sum of squares stops responding before λ is low enough,
// the run ends with [StatusNoProgress] short of the minimum. Moré's trust
// region, which solves for λ, does not have this limit.
//
// # Origin
//
// The L-BFGS started from the unexported minimiser of algo-mixedphase
// (mixedphase/lbfgs.go): the two-loop recursion, the initial scaling, the
// first step and the restart from steepest descent are from there. That
// version backtracked for the sufficient-decrease condition alone and
// allocated two vectors per iteration; the Wolfe line search, the ring
// buffer, the stopping tests and the result are new.
//
// The Levenberg–Marquardt replaces the three-parameter fit of algo-tom
// (decayFloorFit and solve3 in physical/match/decay.go), which solved the
// damped normal equations by Gaussian elimination with damping factors of 10.
// This one takes any residual function; nothing of that code is left but the
// model it was written for, which the tests fit.
//
// # References
//
//   - K. Levenberg, "A method for the solution of certain non-linear problems
//     in least squares", Quarterly of Applied Mathematics 2(2), 1944, 164–168.
//   - D. W. Marquardt, "An algorithm for least-squares estimation of nonlinear
//     parameters", Journal of the Society for Industrial and Applied
//     Mathematics 11(2), 1963, 431–441.
//   - P. Wolfe, "Convergence conditions for ascent methods", SIAM Review
//     11(2), 1969, 226–235.
//   - J. J. Moré, "The Levenberg-Marquardt algorithm: implementation and
//     theory", in G. A. Watson (ed.), Numerical Analysis, Lecture Notes in
//     Mathematics 630, Springer, 1978, 105–116.
//   - J. Nocedal, "Updating quasi-Newton matrices with limited storage",
//     Mathematics of Computation 35(151), 1980, 773–782.
//   - D. C. Liu and J. Nocedal, "On the limited memory BFGS method for large
//     scale optimization", Mathematical Programming 45, 1989, 503–528.
//   - J. E. Dennis and R. B. Schnabel, Numerical Methods for Unconstrained
//     Optimization and Nonlinear Equations, Prentice-Hall, 1983.
//   - J. J. Moré and D. J. Thuente, "Line search algorithms with guaranteed
//     sufficient decrease", ACM Transactions on Mathematical Software 20(3),
//     1994, 286–307.
//   - H. B. Nielsen, "Damping parameter in Marquardt's method", report
//     IMM-REP-1999-05, Technical University of Denmark, 1999.
//   - W. W. Hager and H. Zhang, "A new conjugate gradient method with
//     guaranteed descent and an efficient line search", SIAM Journal on
//     Optimization 16(1), 2005, 170–192.
//   - A. S. Lewis and M. L. Overton, "Nonsmooth optimization via quasi-Newton
//     methods", Mathematical Programming 141, 2013, 135–163.
package optimize
