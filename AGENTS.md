# AGENTS.md

Guidance for coding agents (Claude Code and others) working in this repository.

## Project overview

`algo-linalg` is a pure-Go module with the dense linear algebra and the small
optimisers that the `github.com/cwbudde/algo-*` family shares.

**Module**: `github.com/cwbudde/algo-linalg`

| Package    | Contents                                                                                                |
| ---------- | ------------------------------------------------------------------------------------------------------- |
| `linalg`   | Cholesky (real symmetric, complex Hermitian), least squares by pivoted Householder QR, Hermitian eigen. |
| `optimize` | L-BFGS, Levenberg–Marquardt. Imports `linalg`; `linalg` does not import `optimize`.                     |

Read the package comments (`doc.go`, `optimize/doc.go`) before changing an
algorithm. They name the method, its source and every deviation from it.

## Commands

```bash
just test    # go test ./...
just lint    # golangci-lint
just fmt     # treefmt: gofumpt, gci, shfmt, prettier
just bench   # benchmarks with allocation counts
just ci      # everything CI runs: format, vet, tests with -race, lint, tidy, deps
```

## Rules

1. **The scope is fixed.** Cholesky, linear least squares, a Hermitian
   eigen-solver, L-BFGS and Levenberg–Marquardt. Not in scope: a matrix type,
   sparse storage, SVD, eigenvalues of non-Hermitian matrices, SIMD or
   assembly, constraints in the optimisers. Ask before adding anything else.
2. **Standard library only.** No third-party module, no dependency on a
   sibling, no cgo. Every sibling may depend on this module; it depends on
   none.
3. **Flat storage.** Matrices are row-major slices with explicit dimensions,
   `a[i*cols+j]`. No `[][]T` in the public API. Symmetric and Hermitian
   routines read the lower triangle only.
4. **Hot paths do not allocate.** A routine that is called once per frequency
   bin works in place or on a reusable workspace. Its doc comment says whether
   it allocates, a test asserts it with `testing.AllocsPerRun`, and its
   benchmark calls `b.ReportAllocs()`.
5. **Errors, not panics.** Bad input (dimensions, a matrix that is not positive
   definite, dependent columns, NaN or infinity) returns an error that wraps a
   sentinel for `errors.Is`. Nothing regularises silently: diagonal loading is
   the caller's explicit call.
6. **Deterministic.** No randomness and no goroutines in library code. Tests
   use seeded generators.
7. **Cite the method.** A package that implements a published algorithm names
   the source (author, year) in its package comment and says where it
   deviates. Write from the paper or the textbook, not from another
   implementation: no code from gonum, LAPACK ports, Numerical Recipes or
   similar. Reference values of published test problems may be used with a
   citation; never invent one.
8. **Document every exported identifier**: shapes, storage order, what is
   overwritten, whether it allocates, and each error it can return.
9. **Tests state their tolerance and measure against it.** A solver is checked
   by a defining property (residual, orthogonality, a known solution), not by
   a stored copy of its own output. Tests log the worst value they saw, so a
   tolerance that has become loose is visible.
10. Technical text (code comments, docs, commits) is in English.

## Releasing, and Not Drifting

This module is part of the `github.com/cwbudde/algo-*` family, which is co-developed
across separate repositories. That arrangement failed once already, and the rules below
exist to stop it failing the same way twice.

**What went wrong (August 2026).** The family had drifted onto three different `algo-fft`
versions simultaneously — `algo-pde` on v0.6.15, `algo-dsp` on v0.7.3, `algo-acoustics` on
v0.6.11 — while `algo-fft`'s own `main` sat 97 commits past its latest tag and its
CHANGELOG documented a `v0.7.5` that had never been tagged. Because `algo-fft`'s generic
`PlanReal2D`/`PlanReal3D` had changed signature between the v0.6 and v0.7 lines, _no single
upgrade anywhere would compile_. Untangling it took a day and four coordinated releases.

Three separate mistakes combined to produce that. Each now has a check.

### 1. Do not let work pile up untagged

Work that only exists on `main` cannot be consumed. If you finish something a sibling repo
needs, tag it — do not wait for a milestone.

```bash
just check-unreleased     # how much is sitting past the latest tag?
```

A scheduled CI job (`.github/workflows/dep-drift.yml`) reports this weekly.

### 2. Do not sit on stale siblings

```bash
just check-deps           # are all github.com/cwbudde/* deps at their latest tags?
```

This module has no sibling dependencies and must not get one (rule 2 above), so the check
passes trivially. It stays wired into `just ci` and into the scheduled job, so that a
dependency that slips in is seen at once.

### 3. Never remove or change exported API without the version saying so

Always release through the guard rather than by hand:

```bash
just release-check v0.1.0     # every precondition, without tagging
just tag-release v0.1.0       # runs every precondition, then tags and pushes
```

It refuses to tag when the tree is dirty, when `HEAD` is not a pushed default branch, when the tag
already exists or does not sort after the current one, when siblings are stale, when
`CHANGELOG.md` has no section for the version or an empty one, or when the exported API changed
incompatibly without the version reflecting it. `scripts/release-guard.sh notes v0.1.0` prints the
release notes the tag will carry. Before tagging, move the entries of `## [Unreleased]` in
`CHANGELOG.md` into a section for the version.

**`scripts/release-guard.sh` is a copy.** The canonical one lives in `algo-dsp`, where
`scripts/release_guard_test.go` tests it; every other repository of the family carries a
byte-identical copy. Do not edit it here. Change it in `algo-dsp`, and after the merge run
`scripts/release-guard.sh sync` in this repository. The gate warns when the copy differs.

**That last rule is stricter than semver, deliberately.** Semver exempts `v0.x` — "anything
MAY change at any time" — so `gorelease` will happily approve a _patch_ bump across a
removed symbol. Every module in this family is `v0.x`, so that exemption is exactly the hole
we fell through: `KernelEightStep` was removed and `PlanReal2D` became generic, and nothing
in the version numbers said so. The guard therefore requires a **minor** bump for any
incompatible change while on `v0.x`.

When you do break API, say so in the CHANGELOG in the form a consumer needs: the old
signature, the new signature, and the call-site rewrite. "Changed the solver" does not help
anyone; `CholeskySolve(l, n, b)` → `CholeskySolve(l, n, b, 1)` does.

### Order of operations for a cross-repo change

Releases must flow up the dependency graph, never sideways. This module is at the bottom of
it: it depends on no sibling, and siblings depend on it.

Tag the dependency first, then bump and tag its consumers, then the consumers' consumers.
Bumping a consumer before its dependency is tagged is what forces pseudo-versions into
`go.mod`, and those are how a repo quietly ends up pinned to a commit nobody can find later.
So a change here that a sibling needs is tagged here before the sibling's `go.mod` is touched.
