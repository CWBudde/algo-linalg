package optimize

import (
	"errors"
	"testing"
)

// TestLineariseRejectsAVanishedColumn tests the rule for a column of the
// Jacobian that has lost its influence directly, with a Jacobian whose two
// columns have lengths that the parameters set: column j is x[j] in its first
// entry and zero below.
//
// A column counts as vanished when it is zero, or at most 2⁻⁵² of its norm at
// the current point. Its norm earlier in the run does not enter: a column may
// fade by any factor over several steps.
func TestLineariseRejectsAVanishedColumn(t *testing.T) {
	const m = 3

	residual := func(_, r []float64) { r[0], r[1], r[2] = 1, 1, 1 }

	jacobian := func(x, jac []float64) {
		clear(jac)

		jac[0], jac[1] = x[0], x[1]
	}

	x := []float64{1, 1}

	st, err := newLMState(residual, jacobian, x, m)
	if err != nil {
		t.Fatal(err)
	}

	// look examines the Jacobian at the given point as a trial; move makes
	// that point the current one, as an accepted step does.
	look := func(first, second float64) (lmFault, int) {
		st.xTrial[0], st.xTrial[1] = first, second
		st.residual(st.xTrial, st.rTrial)

		_, _, fault, column := st.linearise(st.xTrial, sumSquares(st.rTrial))

		return fault, column
	}

	move := func(first, second float64) {
		t.Helper()

		if fault, column := look(first, second); fault != lmSound {
			t.Fatalf("columns (%g, %g): fault %d in column %d, want a usable Jacobian", first, second, fault, column)
		}

		st.adopt(3, 0, 0)
	}

	// Before the first point is adopted, only a zero column is a fault: that
	// is the starting point, and the fault becomes an error.
	if fault, column := look(1, 0); fault != lmVanished || column != 1 {
		t.Errorf("zero column at the start: fault %d in column %d, want %d in column 1", fault, column, lmVanished)
	}

	if err := lmVanished.err(1); !errors.Is(err, ErrSingularJacobian) {
		t.Errorf("error of a vanished column: %v, want ErrSingularJacobian", err)
	}

	if err := lmNonFinite.err(0); !errors.Is(err, ErrNonFinite) {
		t.Errorf("error of a column that is not finite: %v, want ErrNonFinite", err)
	}

	if fault, _ := look(1, 1e-100); fault != lmSound {
		t.Errorf("tiny column at the start: fault %d, want none", fault)
	}

	move(1, 1)

	cases := []struct {
		name          string
		first, second float64
		fault         lmFault
		column        int
	}{
		{"a column at 2⁻⁵¹ of the current one", 1, 0x1p-51, lmSound, 0},
		{"a column at 2⁻⁵² of the current one", 1, 0x1p-52, lmVanished, 1},
		{"a column at 2⁻⁶⁰ of the current one", 0x1p-60, 1, lmVanished, 0},
		{"a zero column", 1, 0, lmVanished, 1},
	}

	for _, tc := range cases {
		if fault, column := look(tc.first, tc.second); fault != tc.fault || column != tc.column {
			t.Errorf("%s: fault %d in column %d, want %d in column %d", tc.name, fault, column, tc.fault, tc.column)
		}
	}

	// Three accepted steps take the second column to 2⁻⁹⁰ of what it was at
	// the start, far below 2⁻⁵² of the largest norm it has had. Each step is
	// judged against the point it leaves.
	move(1, 0x1p-30)
	move(1, 0x1p-60)
	move(1, 0x1p-90)

	if st.scale[1] != 1 || st.norms[1] != 0x1p-90 {
		t.Errorf("scale %g and norm %g of the second column, want 1 and 2⁻⁹⁰", st.scale[1], st.norms[1])
	}

	if fault, _ := look(1, 0x1p-141); fault != lmSound {
		t.Errorf("a column at 2⁻⁵¹ of the current one, 2⁻¹⁴¹ of the largest: fault %d, want none", fault)
	}

	if fault, column := look(1, 0x1p-142); fault != lmVanished || column != 1 {
		t.Errorf("a column at 2⁻⁵² of the current one: fault %d in column %d, want %d in column 1", fault, column, lmVanished)
	}

	// A column that is not finite is the other fault.
	if fault, column := look(1e200, 1); fault != lmNonFinite || column != 0 {
		t.Errorf("a column whose square overflows: fault %d in column %d, want %d in column 0", fault, column, lmNonFinite)
	}
}
