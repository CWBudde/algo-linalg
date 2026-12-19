// Package linalg provides the dense linear algebra that the algo-* signal
// processing libraries share: Cholesky factorisation and solve for real
// symmetric and complex Hermitian positive-definite systems, real and complex
// linear least squares, and an eigen-solver for Hermitian matrices. The
// subpackage optimize builds L-BFGS and Levenberg–Marquardt on top of it.
//
// The package is pure Go and uses the standard library only. It is written for
// small and medium matrices, up to a few hundred on a side, that are solved
// very often: one system per frequency bin and iteration is the typical load.
// It is not a general matrix library; there is no matrix type, no sparse
// storage, no SVD and no eigen-solver for non-Hermitian matrices.
//
// # Storage
//
// A matrix is a flat slice in row-major order with its dimensions passed
// alongside: entry (i, j) of a rows×cols matrix a is a[i*cols+j]. Vectors are
// plain slices. Nothing takes or returns a slice of slices.
//
// Routines that work on a symmetric or Hermitian matrix read its lower
// triangle (j ≤ i) only, and of a Hermitian diagonal only the real part. The
// strict upper triangle may hold anything.
//
// # Allocation
//
// The routines of a hot loop do not allocate: [Cholesky], [CholeskySolve],
// [AddDiagonal], their complex counterparts and [EigenHermitian] work in
// place on the caller's slices, and [LeastSquares] is a workspace whose Factor
// and Solve methods reuse its buffers. The functions that allocate are
// [NewLeastSquares] and [NewLeastSquaresComplex], once per shape, and the
// one-call conveniences [SolveLeastSquares] and [SolveLeastSquaresComplex], on
// every call. A returned error value is allocated too; errors are not part of
// a hot loop.
//
// # Errors
//
// Bad input is reported, never answered with a panic or a silent repair. Every
// error wraps one of the sentinel values [ErrDimension],
// [ErrNotPositiveDefinite], [ErrRankDeficient], [ErrNonFinite],
// [ErrNotFactored] and [ErrNoConvergence], to be tested with errors.Is. In
// particular nothing regularises on its own: a matrix that is not positive
// definite is an error from [Cholesky], and the caller decides whether
// [AddDiagonal] is the right answer.
//
// All routines are deterministic. They use no randomness and start no
// goroutines, so the same input gives the same output, bit for bit, on one
// platform. Inner products are accumulated in four partial sums (two for
// complex data) in a fixed order, which is faster than a single running sum
// and rounds differently from it, but always in the same way. The functions are safe for concurrent use on distinct slices; a
// [LeastSquares] workspace serves one goroutine at a time.
//
// # Methods
//
// The algorithms are the textbook ones of Golub & Van Loan (2013). Section
// numbers refer to the fourth edition.
//
// Cholesky: the row-oriented (Cholesky–Banachiewicz) form of the
// factorisation A = L·Lᴴ, section 4.2, without pivoting and without blocking.
// The solve is forward and back substitution, section 3.1.
//
// Least squares: Householder QR, sections 5.1 and 5.2, with column pivoting,
// section 5.4, the pivoting rule being that of Businger & Golub (1965). The
// normal equations are not used, because they square the condition number:
// the package tests include a polynomial fit that loses more than five digits
// that way.
// There are three deviations from the textbook algorithm. The columns are
// scaled to unit norm before the factorisation, so that the pivoting and the
// rank decision do not depend on the units of the unknowns. The column norms
// are not downdated by subtracting squares, which cancels, but as a product,
// and are recomputed when they have fallen to 1e-4 of their last exact value,
// in the manner of the LINPACK routine of Dongarra, Bunch, Moler & Stewart
// (1979). And a rank-deficient matrix is an error: the algorithm stops at the
// first negligible pivot and returns [ErrRankDeficient]; it does not go on to
// a basic or minimum-norm solution. [LeastSquares.Factor] states the
// tolerance.
//
// Hermitian eigenproblem: the cyclic-by-row Jacobi method, section 8.5, with
// the complex rotation obtained by first turning the pivot entry real with a
// diagonal phase. Jacobi is slower than tridiagonalisation followed by QR
// iteration, by a moderate constant factor at the sizes this package is for;
// in exchange it is short, needs no workspace and yields eigenvectors that
// are orthonormal to rounding error. There are two deviations from the
// textbook. The matrix is first scaled by a power of two, so that its entries
// are of order one. And the threshold is absolute: an off-diagonal entry at or
// below 2⁻⁵²/n times the Frobenius norm of the matrix is set to zero and not
// rotated, and the iteration ends with the first sweep that rotates nothing.
// Eigenvalues are therefore accurate relative to the norm of the matrix, not
// each relative to itself. The threshold is also what keeps a negligible
// complex entry from being rotated with a phase that rounding has spoilt. The
// cyclic method converges quadratically when the eigenvalues are distinct;
// with heavily repeated eigenvalues in a general basis it converges linearly
// until its last sweep and needs two to three times as many sweeps.
//
// # Origin
//
// The code was seeded from unexported routines of two sibling modules and
// replaces them: the real Cholesky factorisation and solve from
// algo-mixedphase (mixedphase/normal.go), and the Jacobi eigen-solver from
// algo-tom (physical/match/linalg.go). The complex Cholesky is new. The
// least-squares solver is new as well: both siblings solved the normal
// equations, algo-tom by Gaussian elimination (solveLeastSquares and
// solveDense in the same file).
//
// # References
//
//   - G. H. Golub and C. F. Van Loan, Matrix Computations, 4th edition, Johns
//     Hopkins University Press, 2013.
//   - P. Businger and G. H. Golub, "Linear least squares solutions by
//     Householder transformations", Numerische Mathematik 7, 1965, 269–276.
//   - J. J. Dongarra, J. R. Bunch, C. B. Moler and G. W. Stewart, LINPACK
//     Users' Guide, SIAM, 1979.
package linalg
