"""Keep the package version and both notebook indexes in sync."""

import json
import re
import tomllib
from pathlib import Path

import quscope

ROOT = Path(__file__).resolve().parents[1]


def test_versions_agree():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    for module in (quscope, quscope.quantum_ctem, quscope.simulations, quscope.utils):
        assert module.__version__ == project["version"]


def test_gallery_matches_notebooks():
    folder = ROOT / "notebooks"
    sources = sorted(folder.glob("*.ipynb"), key=lambda path: path.stem)
    index = (folder / "README.md").read_text()
    gallery = (ROOT / "docs/notebooks.rst").read_text()
    assert sources
    assert re.findall(r"^   notebooks/(?!README$)(\S+)$", gallery, re.M) == [
        path.stem for path in sources
    ]
    for path in sources:
        assert f"]({path.name})" in index
        cells = json.loads(path.read_text())["cells"]
        assert "".join(cells[0]["source"]).startswith(f"# {path.name.split('_')[0]} · ")
        for cell in cells:
            if cell["cell_type"] == "markdown":
                for target in re.findall(
                    r"\]\(([^:/)]+\.ipynb)\)", "".join(cell["source"])
                ):
                    assert (folder / target).is_file()
