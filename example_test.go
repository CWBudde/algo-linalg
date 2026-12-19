package linalg_test

import (
	"errors"
	"fmt"

	"github.com/cwbudde/algo-linalg"
)

// Solve a symmetric positive-definite system in place.
func ExampleCholesky() {
	// Row-major; only the lower triangle is read.
	a := []float64{
		4, 0, 0,
		2, 5, 0,
		0, 1, 3,
	}
	b := []float64{2, 7, 7}

	if err := linalg.Cholesky(a, 3); err != nil {
		fmt.Println(err)

		return
	}

	// b becomes the solution.
	if err := linalg.CholeskySolve(a, 3, b, 1); err != nil {
		fmt.Println(err)

		return
	}

	fmt.Printf("%.4f\n", b)
	// Output: [0.0000 1.0000 2.0000]
}

// A Hermitian system, and what an indefinite matrix looks like to the caller.
func ExampleCholeskyComplex() {
	a := []complex128{
		2, 0,
		complex(0, -1), 2,
	}
	b := []complex128{complex(3, 4), complex(5, -3)}

	if err := linalg.CholeskyComplex(a, 2); err != nil {
		fmt.Println(err)

		return
	}

	if err := linalg.CholeskySolveComplex(a, 2, b, 1); err != nil {
		fmt.Println(err)

		return
	}

	fmt.Printf("%.4f\n", b)

	indefinite := []complex128{1, 0, 2, 1}
	err := linalg.CholeskyComplex(indefinite, 2)
	fmt.Println(errors.Is(err, linalg.ErrNotPositiveDefinite))
	// Output:
	// [(1.0000+1.0000i) (2.0000-1.0000i)]
	// true
}

// Fit a straight line through four points with a reusable workspace.
func ExampleLeastSquares() {
	// Rows are (1, t) for t = 0, 1, 2, 3.
	a := []float64{
		1, 0,
		1, 1,
		1, 2,
		1, 3,
	}
	y := []float64{1.1, 2.9, 5.1, 6.9}

	ls, err := linalg.NewLeastSquares(4, 2)
	if err != nil {
		fmt.Println(err)

		return
	}

	// Factor once, then solve for as many right-hand sides as needed. Neither
	// call allocates.
	if err := ls.Factor(a); err != nil {
		fmt.Println(err)

		return
	}

	line := make([]float64, 2)
	if err := ls.Solve(line, y); err != nil {
		fmt.Println(err)

		return
	}

	fmt.Printf("intercept %.4f, slope %.4f\n", line[0], line[1])
	// Output: intercept 1.0600, slope 1.9600
}

// Dependent columns are an error, not a regularised answer.
func ExampleSolveLeastSquares() {
	// The second column is twice the first.
	a := []float64{
		1, 2,
		2, 4,
		3, 6,
	}

	_, err := linalg.SolveLeastSquares(a, 3, 2, []float64{1, 2, 3})
	fmt.Println(errors.Is(err, linalg.ErrRankDeficient))
	// Output: true
}

// Eigenvalues come out in ascending order, eigenvectors as rows.
func ExampleEigenHermitian() {
	const n = 2

	a := []complex128{
		2, 0,
		complex(0, -1), 2,
	}
	values := make([]float64, n)
	vectors := make([]complex128, n*n)

	// a is destroyed.
	if err := linalg.EigenHermitian(a, n, values, vectors); err != nil {
		fmt.Println(err)

		return
	}

	fmt.Printf("%.4f\n", values)

	// The eigenvector of the larger eigenvalue, up to a phase: equal
	// magnitudes in both entries.
	largest := vectors[1*n : 2*n]
	fmt.Printf("%.4f %.4f\n", real(largest[0])*real(largest[0])+imag(largest[0])*imag(largest[0]),
		real(largest[1])*real(largest[1])+imag(largest[1])*imag(largest[1]))
	// Output:
	// [1.0000 3.0000]
	// 0.5000 0.5000
}
