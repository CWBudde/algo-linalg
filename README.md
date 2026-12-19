# algo-linalg

Dense linear algebra and small optimisers in pure Go, for the `algo-*` family
of signal-processing libraries.

**Module**: `github.com/cwbudde/algo-linalg`

```bash
go get github.com/cwbudde/algo-linalg
```

The module has no dependencies outside the standard library, no cgo and no
assembly. It is written for small and medium matrices, up to a few hundred on a
side, that are solved very often: one Hermitian system per frequency bin and
iteration is the typical load. It is not a general matrix library.

| Package    | Contents                                                                                                                            |
| ---------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `linalg`   | Cholesky factorisation and solve (real symmetric, complex Hermitian), linear least squares (real, complex), Hermitian eigen-solver. |
| `optimize` | L-BFGS for smooth unconstrained minimisation, Levenberg–Marquardt for nonlinear least squares.                                      |

Not included, on purpose: a matrix type, sparse storage, SVD, eigenvalues of
non-Hermitian matrices, SIMD, bounds or constraints in the optimisers.

## Conventions

- **Storage.** A matrix is a flat slice in row-major order with its dimensions
  passed alongside: entry `(i, j)` of a `rows×cols` matrix is `a[i*cols+j]`.
  There is no `[][]T` in the API.
- **Triangles.** Routines for symmetric and Hermitian matrices read the lower
  triangle (`j ≤ i`) only, and of a Hermitian diagonal only the real part.
- **Allocation.** The routines of a hot loop work in place or on a reusable
  workspace and do not allocate. Each doc comment says so; the tests assert it
  and the benchmarks report it.
- **Errors.** Bad input is an error, never a panic and never a silent repair.
  Every error wraps a sentinel (`ErrDimension`, `ErrNotPositiveDefinite`,
  `ErrRankDeficient`, `ErrNonFinite`, …) for `errors.Is`. Nothing regularises
  on its own.
- **Determinism.** No randomness, no goroutines: the same input gives the same
  output.

## Cholesky

```go
// A = L·Lᵀ in place; only the lower triangle of a is read.
a := []float64{
	4, 0, 0,
	2, 5, 0,
	0, 1, 3,
}
b := []float64{2, 7, 7}

if err := linalg.Cholesky(a, 3); err != nil {
	// errors.Is(err, linalg.ErrNotPositiveDefinite)
}

err := linalg.CholeskySolve(a, 3, b, 1) // b is now x = (0, 1, 2)
```

`CholeskyComplex` and `CholeskySolveComplex` do the same for a Hermitian
matrix, `A = L·Lᴴ`. The last argument of the solve is the number of right-hand
sides: `b` is an `n×nrhs` row-major matrix and is overwritten by the solution.

Diagonal loading (Tikhonov regularisation) is a separate, explicit call:

```go
linalg.AddDiagonal(a, n, 1e-6*trace/float64(n))
```

## Least squares

`min ‖A·x − b‖₂` by Householder QR with column pivoting, not by the normal
equations, which square the condition number.

```go
ls, err := linalg.NewLeastSquares(rows, cols) // allocates once

for /* every matrix of that shape */ {
	if err := ls.Factor(a); err != nil { // a is not modified
		// errors.Is(err, linalg.ErrRankDeficient)
	}

	err = ls.Solve(x, b) // one right-hand side per call, as often as needed
}
```

`LeastSquaresComplex` is the complex counterpart. `SolveLeastSquares` and
`SolveLeastSquaresComplex` do everything in one call and allocate.

A matrix with dependent columns is an error. The columns are scaled to unit
norm first, and `Factor` returns `ErrRankDeficient` when the part of a column
that is orthogonal to the columns before it is at most `max(rows, 16)·2⁻⁵²` of
the column. The module does not compute minimum-norm solutions.

## Hermitian eigenproblem

```go
values := make([]float64, n)       // ascending
vectors := make([]complex128, n*n) // eigenvector k is vectors[k*n:(k+1)*n]

err := linalg.EigenHermitian(a, n, values, vectors) // a is destroyed
```

Cyclic Jacobi, in place and without allocation. The cost is O(n³) per sweep,
and a random matrix of 3 to 128 rows takes 3 to 9 sweeps, which suits
covariance matrices of a few dozen rows. A matrix with heavily repeated
eigenvalues in a general basis takes two to three times as many sweeps. The
eigenvalues are accurate relative to the norm of the matrix, not each relative
to itself.

## L-BFGS

```go
objective := func(x, grad []float64) float64 {
	a := 1 - x[0]
	b := x[1] - x[0]*x[0]

	grad[0] = -2*a - 400*x[0]*b
	grad[1] = 200 * b

	return a*a + 100*b*b
}

x := []float64{-1.2, 1}

result, err := optimize.LBFGS(objective, x, optimize.LBFGSOptions{})
// x ≈ (1, 1); result.Status == optimize.StatusGradientTolerance
```

## Levenberg–Marquardt

```go
// Fit A·exp(−t/τ) + N; x = (A, τ, N).
residual := func(x, r []float64) {
	for i, t := range times {
		r[i] = x[0]*math.Exp(-t/x[1]) + x[2] - values[i]
	}
}

x := []float64{1, 0.1, 0}

result, err := optimize.LevenbergMarquardt(residual, nil, x, len(times), optimize.LMOptions{})
// result.Status.Converged()
```

The second argument is the Jacobian, `func(x, jac []float64)` with
`jac[i*len(x)+j] = ∂r[i]/∂x[j]`. With `nil` it is formed by central
differences. Each parameter is then perturbed by 6e-6 times the larger of its
magnitude and its typical size, which is its starting value, or 1 for a start
at zero. Where the starting value says nothing about the size of a parameter,
set `LMOptions.TypicalSize`: a start at zero for a parameter of the order 1e-9
gets a step that is far too long, and a start at 1e-18 one that is below the
rounding of the residuals.

Both optimisers return an error only when they cannot start. A run that ends
reports a `Status`: a tolerance that was met, the iteration limit, or
`StatusNoProgress`. Levenberg–Marquardt reports the step and the function
tolerance only for a step that the damping has not shortened; a run in which
no step can be taken ends with `StatusNoProgress`. L-BFGS ends with
`StatusNoProgress` when the latest half of its iterations, at least twenty,
brought neither a lower value nor a smaller gradient.

## Methods and references

Each package documents its method, the source it follows and where it deviates,
in its package comment (`go doc github.com/cwbudde/algo-linalg` and
`go doc github.com/cwbudde/algo-linalg/optimize`). In short:

- Cholesky, Householder QR with column pivoting, cyclic Jacobi: G. H. Golub and
  C. F. Van Loan, _Matrix Computations_, 4th edition, 2013. Pivoting rule:
  P. Businger and G. H. Golub, 1965.
- L-BFGS: J. Nocedal, 1980 (two-loop recursion); D. C. Liu and J. Nocedal, 1989
  (initial scaling). Line search: bracketing for the weak Wolfe conditions
  (P. Wolfe, 1969; A. S. Lewis and M. L. Overton, 2013) with the approximate
  Wolfe condition of W. W. Hager and H. Zhang, 2005, in place of the
  Moré–Thuente search of the original.
- Levenberg–Marquardt: K. Levenberg, 1944; D. W. Marquardt, 1963; scaling and
  stopping tests of J. J. Moré, 1978; damping update of H. B. Nielsen, 1999;
  difference step of J. E. Dennis and R. B. Schnabel, 1983.

The tests check the Levenberg–Marquardt solver against certified values of the
[NIST StRD nonlinear regression datasets](https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml)
Misra1a, Lanczos3 and BoxBOD.

The code was seeded from unexported routines of `algo-mixedphase` (real
Cholesky, L-BFGS) and `algo-tom` (Jacobi eigen-solver, the decay fit that the
Levenberg–Marquardt solver generalises), which it is meant to replace.

## Development

```bash
just test   # go test ./...
just lint   # golangci-lint
just fmt    # treefmt: gofumpt, gci, shfmt, prettier
just bench  # benchmarks with allocation counts
just ci     # everything CI runs
```

See [AGENTS.md](AGENTS.md) for the rules of the repository and for how to
release.

## Status

Version 0, not yet tagged. The API may still change; an incompatible change
gets a minor version and an entry in [CHANGELOG.md](CHANGELOG.md).

## License

MIT, see [LICENSE](LICENSE).
