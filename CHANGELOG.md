# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

## [v0.1.0] - 2026-12-20

First tagged release.

### Added

- Package `linalg`: Cholesky factorisation of real symmetric and complex
  Hermitian positive-definite matrices, `Cholesky` and `CholeskyComplex`, and
  the solves `CholeskySolve` and `CholeskySolveComplex` for one or several
  right-hand sides. All work in place on flat row-major slices, read the lower
  triangle only and do not allocate. A matrix that is not positive definite
  returns `ErrNotPositiveDefinite`; nothing is regularised silently. A pivot
  counts as not positive when it is at most `max(n, 16)·2⁻⁵²` of its diagonal
  entry, which catches most but not all matrices that are singular to
  rounding. `AddDiagonal` and `AddDiagonalComplex` are the explicit diagonal
  loading.
- Package `linalg`: linear least squares, `min ‖A·x − b‖₂`, for real and
  complex matrices with at least as many rows as columns, by Householder QR
  with column pivoting (Golub & Van Loan 2013; Businger & Golub 1965).
  `LeastSquares` and `LeastSquaresComplex` are workspaces for one shape whose
  `Factor` and `Solve` do not allocate; `SolveLeastSquares` and
  `SolveLeastSquaresComplex` are the one-call forms. The columns are scaled to
  unit norm first; a column whose part orthogonal to the columns before it is
  at most `max(rows, 16)·2⁻⁵²` of the column makes `Factor` return
  `ErrRankDeficient`,
  and `Rank` reports how many independent columns were found. There is no
  minimum-norm solution.
- Package `linalg`: `EigenHermitian`, all eigenvalues (ascending) and
  orthonormal eigenvectors (as rows) of a complex Hermitian matrix by the
  cyclic Jacobi method, in place and without allocation. The eigenvalues are
  accurate relative to the norm of the matrix. A random matrix of 3 to 128
  rows takes 3 to 9 sweeps; heavily repeated eigenvalues in a general basis
  take two to three times as many.
- Package `optimize`: `LBFGS`, limited-memory BFGS (Nocedal 1980; Liu &
  Nocedal 1989) for a function given by value and gradient, with a bracketing
  line search for the weak Wolfe conditions and the approximate Wolfe
  condition of Hager & Zhang (2005) below the resolution of the function
  value. The result reports iterations, evaluations and a `Status`. The run
  ends with `StatusNoProgress` when the latest half of its iterations, at
  least twenty, brought neither a lower value nor a smaller gradient norm.
- Package `optimize`: `LevenbergMarquardt` for nonlinear least squares with a
  general residual function (Levenberg 1944; Marquardt 1963), with the scaling
  and stopping tests of Moré (1978) and the damping update of Nielsen (1999).
  The Jacobian is supplied by the caller or formed by central differences with
  the step of Dennis & Schnabel (1983), `ε^(1/3)·max(|xⱼ|, typicalⱼ)`; the
  typical sizes come from `LMOptions.TypicalSize` and default to the magnitude
  of the starting value, or 1 for a start at zero. The damped step is computed
  by QR, not from the normal equations. A Jacobian with a zero column at the
  starting point returns `ErrSingularJacobian`; later in a run a point at
  which a column is zero or below `2⁻⁵²` of its norm at the current point is a
  rejected step. The step and function tolerances are met only by a step that
  the damping has not shortened (`λ·Dⱼ² ≤ ‖Jⱼ‖²` for every column), a
  deviation from Moré and Nielsen; a run whose steps all fail ends with
  `StatusNoProgress`. Tested against the certified values of the NIST StRD
  problems Misra1a, Lanczos3 and BoxBOD.
- Sentinel errors for `errors.Is`: `ErrDimension`, `ErrNotPositiveDefinite`,
  `ErrRankDeficient`, `ErrNonFinite`, `ErrNotFactored`, `ErrNoConvergence` in
  `linalg`; `ErrNilFunction`, `ErrSingularJacobian` and the two shared ones,
  `ErrDimension` and `ErrNonFinite`, in `optimize`.
- The code was seeded from unexported routines of `algo-mixedphase`
  (`normal.go`, `lbfgs.go`) and `algo-tom` (`physical/match/linalg.go`,
  `decay.go`). The package comments say what was kept and what changed.
