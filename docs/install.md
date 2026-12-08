# Install

AMTAL is installed from its source code. You need git and one of mamba, conda or uv.

## 1. Download the code

```
git clone https://github.com/bskubi/amtal.git
cd amtal
```

This makes a folder named `amtal` holding the code. Run the commands below inside it.

## 2. Make an environment and install AMTAL into it

With mamba or conda:

```
mamba env create -f environment.yml
mamba activate amtal
```

This makes an environment named `amtal` with Python 3.12, AMTAL and every optional part. Activate it in each new terminal before you use AMTAL.

With uv instead:

```
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[test,umap,leiden]"
source .venv/bin/activate
```

Or into an environment you already have, with Python 3.12 or 3.13: `python -m pip install -e ".[test,umap,leiden]"`.

## 3. Check that it works

```
amtal --help
```

This lists the commands. Go on to [Getting started](getting-started.md).

## Details

AMTAL is installed in editable mode (the `-e`): it runs from the folder you downloaded, so `git pull` in that folder updates it.

AMTAL needs Python 3.12 or 3.13. A dependency, `pybigtools` (the genome-browser files), has no build for Python 3.14 or later yet. pip refuses newer versions with a message rather than trying to compile it.

The optional parts, named in the brackets when you install with pip or uv:

- `test` is needed to run the tests.
- `leiden` is needed for `amtal leiden` ([Leiden clustering](leiden.md)).
- `umap`: add it to the extras (`".[test,umap]"`) for a UMAP layout in the outputs (`[outputs] umap = true`) and its plots (`umap_colors`).
- `headway` (`".[test,umap,headway]"`, headway 0.13 or later) is needed for the sweep's atlas and the method's headway. See [The method's headway](headway.md) and [The atlas](atlas.md).
