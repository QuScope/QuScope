# GitHub Workflows for QuScope

This directory contains GitHub Actions workflows for the QuScope project.

## Workflows

### `workflow.yml` - PyPI publishing
- **Purpose**: Publishes the package to PyPI
- **Trigger**: When a GitHub release is published, or a manual run from the Actions tab
- **Environment**: `pypi`
- **Features**:
  - Runs the tests on Python 3.11 and 3.12 before publishing
  - Builds the wheel and sdist and checks them with `twine check --strict`
  - Uploads with the `PYPI_API_TOKEN` repository secret
  - Skips files already on PyPI, so a second run of the same version passes

Token uploads do not generate trusted-publishing attestations.

### `tests.yml` - Continuous Integration
- **Purpose**: Runs tests and checks on every push and pull request
- **Trigger**: Push to main/dev branches, PRs to main
- **Features**:
  - Tests across Python 3.11-3.12
  - Linting with flake8
  - Documentation building
  - Import verification

## Setup Instructions

### 1. Add the PyPI token

1. On [PyPI](https://pypi.org), create an API token scoped to the `quscope` project
2. In the repository settings, open "Secrets and variables" → "Actions"
3. Save the token as a repository secret named `PYPI_API_TOKEN`

### 2. Configure GitHub Environment

1. Go to the repository settings
2. Navigate to "Environments"
3. Create an environment named `pypi`
4. Optionally add protection rules such as required reviewers

### 3. Create a Release

To publish to PyPI:

1. Go to GitHub → Releases → "Create a new release"
2. Create a new tag (e.g., `v0.1.0`)
3. Fill in release notes
4. Click "Publish release"

The workflow will automatically:
- Run tests
- Build the package
- Publish to PyPI

## Manual Publishing

If you prefer manual publishing:

```bash
# Build the package
./scripts/build_and_publish.sh

# Upload to PyPI (requires API token)
python -m twine upload dist/*
```
