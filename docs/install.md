# Install

There are two ways to install AMTAL. Use the conda package to run AMTAL. Install from source if you want to read or change the code, or to run the tests.

## The conda package

You need mamba or conda.

```
mamba create -n amtal -c bskubi -c conda-forge -c bioconda amtal
mamba activate amtal
amtal --help
```

The first command makes an environment named `amtal` holding AMTAL and everything it needs. The last one lists AMTAL's commands, which shows that the install worked. Activate the environment in each new terminal before you use AMTAL.

The package has everything except headway, which the atlas needs ([The atlas](atlas.md)). Add it with `pip install headway` in the same environment.

Go on to [Getting started](getting-started.md).

## From source

You need git and one of mamba, conda or uv.

1. Download the code:

   ```
   git clone https://github.com/bskubi/amtal.git
   cd amtal
   ```

   This makes a folder named `amtal` holding the code. Run the next commands inside it.

2. Make an environment and install AMTAL into it. With mamba or conda:

   ```
   mamba env create -f environment.yml
   mamba activate amtal
   ```

   This makes an environment named `amtal` with Python 3.12, AMTAL and every optional part.

   With uv instead:

   ```
   uv venv --python 3.12 .venv
   uv pip install --python .venv/bin/python -e ".[test,umap,leiden]"
   source .venv/bin/activate
   ```

   Or into an environment you already have, with Python 3.12 or 3.13: `python -m pip install -e ".[test,umap,leiden]"`.

3. Check that it works: `amtal --help` lists the commands.

## Details

From source, AMTAL is installed in editable mode (the `-e`): it runs from the folder you downloaded, so `git pull` in that folder updates it.

AMTAL needs Python 3.12 or 3.13. A dependency, `pybigtools` (the genome-browser files), has no build for Python 3.14 or later yet. pip refuses newer versions with a message rather than trying to compile it.

The optional parts, named in the brackets when you install from source with pip or uv:

- `test` is needed to run the tests.
- `leiden` is needed for `amtal leiden` ([Leiden clustering](leiden.md)).
- `umap`: add it to the extras (`".[test,umap]"`) for a UMAP layout in the outputs (`[outputs] umap = true`) and its plots (`umap_colors`).
- `headway` (`".[test,umap,headway]"`, headway 0.13 or later) is needed for the sweep's atlas and the method's headway. See [The method's headway](headway.md) and [The atlas](atlas.md).
