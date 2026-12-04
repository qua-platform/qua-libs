# Contributing to Quantum Dots QUAlibration Graphs

This directory contains QUAlibration nodes and utilities for quantum dots. We welcome fixes, new nodes, and improvements.

## Quick Start

1. Go to the quantum dots directory:
   ```bash
   cd qualibration_graphs/quantum_dots
   ```
2. Create a uv environment (Python 3.11 is recommended; `virtual-qpu` requires 3.11+):
   ```bash
   uv venv .venv --python 3.11
   ```
3. Install the package with its dev dependencies:
   ```bash
   uv sync --dev
   ```

Optional: to develop against a local copy of `quam-builder` instead of the version pulled from its default branch, clone
it and install it in editable mode:
```bash
git clone https://github.com/qua-platform/quam-builder
uv pip install -e <path-to-quam-builder>
```

## Running Tests

From `qualibration_graphs/quantum_dots/`, run:
```bash
uv run pytest calibration_utils
```

Simulation tests for the calibration nodes are not in this repository yet.

## Formatting

Code must pass `black` with a line length of 120 (configured in the root `pyproject.toml`). The CI workflow
(`.github/workflows/on-pull-request.yml`) runs `black --check .` on every PR; it does not run tests.

## Branch Names and Commit Messages

We recommend branch names that start with:
`feature/`, `bugfix/`, `hotfix/`, `chore/`, `refactor/`, `experiment/`, or `release/`.

We also recommend Conventional Commits style for commit messages, for example:
```
feat(quantum_dots): add new chevron node
fix(quantum_dots): correct Ramsey fit bounds
```

## Contribution Workflow

1. Create a branch for your changes.
2. Make your edits and run relevant tests.
3. Open a PR with a short summary and test results.

If you need help, open an issue or ask in your PR.
