"""Sphinx settings for AMTAL's documentation (built by Read the Docs from .readthedocs.yaml). The pages are Markdown,
read by MyST. Build it yourself: pip install -r docs/requirements.txt, then sphinx-build -W docs docs/_build/html"""
import tomllib
from pathlib import Path

project = "AMTAL"
release = version = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]["version"]
extensions = ["myst_parser"]
myst_enable_extensions = ["dollarmath", "amsmath"]     # $...$ and $$...$$ equations
myst_heading_anchors = 4                               # #anchors for headings, named as GitHub names them
exclude_patterns = ["_build"]
html_theme = "furo"
html_title = "AMTAL"
