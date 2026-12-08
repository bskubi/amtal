# Install

With conda or mamba, from this folder:

```
mamba env create -f environment.yml
mamba activate amtal
```

This makes an environment named `amtal` with Python 3.12 and AMTAL installed in editable mode with every optional part.

With uv instead:

```
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[test]"
```

Or into an environment of your own: `mamba create -n amtal python=3.12`, then `python -m pip install -e ".[test]"` in that environment.

AMTAL needs Python 3.12 or 3.13. A dependency, `pybigtools` (the genome-browser files), has no build for Python 3.14 or later yet. pip refuses newer versions with a message rather than trying to compile it.

The optional parts, if you install with pip or uv:

- Add `umap` to the extras (`".[test,umap]"`) for a UMAP layout in the outputs (`[outputs] umap = true`) and its plots (`umap_colors`).
- Add `headway` (`".[test,umap,headway]"`, headway 0.13 or later) for the sweep's atlas and the method's headway. See [The method's headway](headway.md) and [The atlas](atlas.md).
