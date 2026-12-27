# GitHub Workflows for QuScope

This directory contains GitHub Actions workflows for the QuScope project.

## Workflows

### `workflow.yml` - PyPI Publishing
- **Purpose**: Automatically publishes the package to PyPI when a release is created
- **Trigger**: When a GitHub release is published
- **Environment**: Uses the `pypi` environment (needs to be configured in repository settings)
- **Features**:
  - Runs tests across Python 3.11-3.12 before publishing
  - Uses trusted publishing (no API tokens needed)
  - Builds and verifies the package before upload

### `publish-pypi.yml` - Manual PyPI upload

An explicit manual run uses the repository API token. Published releases use
`workflow.yml` for testing and trusted publishing.

### `tests.yml` - Continuous Integration
- **Purpose**: Runs tests and checks on every push and pull request
- **Trigger**: Push to main/dev branches, PRs to main
- **Features**:
  - Tests across Python 3.11-3.12
  - Linting with flake8
  - Documentation building
  - Import verification

## Setup Instructions

### 1. Configure PyPI Trusted Publishing

1. Go to [PyPI](https://pypi.org) and log in
2. Go to "Your projects" → "Manage" → "Publishing"
3. Add a new trusted publisher with:
   - **Owner**: QuScope
   - **Repository name**: QuScope
   - **Workflow name**: workflow.yml
   - **Environment name**: pypi

### 2. Configure GitHub Environment

1. Go to your GitHub repository settings
2. Navigate to "Environments"
3. Create a new environment named `pypi`
4. Optionally add protection rules (recommended):
   - Required reviewers
   - Deployment tag rules allowing release tags (for example, `v*`)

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

### Troubleshooting trusted publishing

If publishing fails with `invalid-publisher`, a PyPI project owner must check
the trusted publisher in the `quscope` project's Publishing settings. Its
owner, repository, workflow filename, and environment must match the values
in step 1 exactly. The GitHub environment alone does not configure PyPI.

After correcting the PyPI settings, rerun the failed GitHub Actions job.
Reruns use the original release tag's workflow, not changes made later to a
branch. For example, the failed v0.4.0 run uses `workflow.yml` and the `pypi`
environment.

## Manual Publishing

If you prefer manual publishing:

```bash
# Build the package
./scripts/build_and_publish.sh

# Upload to PyPI (requires API token)
python -m twine upload dist/*
```
