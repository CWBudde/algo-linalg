set shell := ["bash", "-uc"]

export GOPRIVATE := "github.com/cwbudde"

# Default recipe - show available commands
default:
    @just --list

# Format all code using treefmt
fmt:
    treefmt --allow-missing-formatter

# Check if code is formatted correctly
check-formatted:
    treefmt --allow-missing-formatter --fail-on-change

# Run go vet
vet:
    go vet ./...

# Run linters
lint:
    golangci-lint run --timeout=2m ./...

# Run linters with auto-fix
lint-fix:
    golangci-lint run --fix --timeout=2m ./...

# Ensure go.mod is tidy (there is no go.sum while there are no dependencies)
check-tidy:
    go mod tidy
    git diff --exit-code go.mod
    if [ -f go.sum ]; then git diff --exit-code go.sum; fi

# Run all tests
test:
    go test -count=1 ./...

# Run all tests with the race detector
test-race:
    go test -race -count=1 ./...

# Run tests with coverage
test-coverage:
    go test -coverprofile=coverage.out ./...
    go tool cover -html=coverage.out -o coverage.html

# Run benchmarks
bench:
    go test -run=^$ -bench=. -benchmem ./...

# Run all checks: formatting, vet, race tests, lint, tidiness, sibling deps
ci: check-formatted vet test-race lint check-tidy check-deps

fix:
    just lint-fix
    just fmt

# Clean build artifacts
clean:
    rm -f coverage.out coverage.html

# Are all github.com/cwbudde/* dependencies at their latest tags?
check-deps:
    ./scripts/release-guard.sh deps

# How much work is sitting on main past the latest tag?
check-unreleased:
    ./scripts/release-guard.sh unreleased

# Check every release precondition for VERSION without tagging anything.
release-check VERSION:
    ./scripts/release-guard.sh gate {{VERSION}}

# The gate refuses on a dirty tree, stale siblings, a missing or empty
# CHANGELOG section, or an incompatible API change the version does not
# signal; see AGENTS.md.
# Tag VERSION: run the full gate, then create and push the annotated tag
tag-release VERSION:
    ./scripts/release-guard.sh tag {{VERSION}}
