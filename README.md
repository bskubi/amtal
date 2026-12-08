# AMTAL

AMTAL embeds single cells from their sparse CG methylation calls. You give it a table of cells and the files holding their calls. It gives back a table with every cell's place in an embedding, ready for clustering and plotting.

It works in four steps:

1. **Region sets.** It groups the genome's CGs into region sets. You can give these as a table, or let a feature tree build them from labelled BED files.
2. **Pseudogroups.** It groups cells into pseudogroups by their methylation in those region sets.
3. **Templates.** It learns genome-wide methylation templates from the pseudogroups' profiles.
4. **Coefficients.** It places every cell by its coefficients on the templates.

Every stage is saved in a checkpoint store, so a second run with other settings redoes only the stages those settings reach.

The name stands for Annotation-guided Methylation Template Axes for Left-out cells:

- The annotations are the labelled regions the feature tree is built from.
- The template axes are the methylation templates, on which a cell's coefficients are its coordinates.
- The cells are left out because each cell is placed on template values fitted from the other fold of cells, not from its own.

## Documentation

The documentation is in [docs/](docs/index.md), one page per topic. It is built for Read the Docs with Sphinx (`docs/conf.py`); to build it yourself: `pip install -r docs/requirements.txt`, then `sphinx-build -W docs docs/_build/html`.

| you want to | read |
|---|---|
| run AMTAL on your own cells for the first time | [Install](docs/install.md), [Getting started](docs/getting-started.md) |
| tell it which differences are technical and which are biology | [Describing your experiment](docs/experiment.md) |
| build region sets from annotations | [The feature tree](docs/feature-tree.md), [Region builders](docs/region-builders.md) |
| compare settings and judge the embeddings | [Sweeps](docs/sweeps.md), [Benchmarks](docs/benchmarks.md), [The atlas](docs/atlas.md) |
| cluster the embedding you chose | [Leiden clustering](docs/leiden.md) |
| look up a command, a setting or an output file | [Commands](docs/commands.md), [Settings](docs/settings.md), [Outputs](docs/outputs.md) |
| look up a word | [Terms](docs/terms.md) |
| follow the maths | [The method](docs/method.md), [The method's headway](docs/headway.md) |
| read the code | [ARCHITECTURE.md](ARCHITECTURE.md) (its layers, the stages and one line per module), [Stages](docs/stages.md), [Tours of the code](docs/tours.md) |

## Install

```
git clone https://github.com/bskubi/amtal.git
cd amtal
mamba env create -f environment.yml
mamba activate amtal
```

This downloads the code into a folder named `amtal` and makes an environment, also named `amtal`, with Python 3.12, AMTAL and every optional part.

Installing with uv or pip, and the optional parts: [Install](docs/install.md).

## Getting started

Three commands take you from a metadata table to a first embedding. The metadata table has one row per cell: its h5 file, its barcode in that file, and whatever is known about it.

```
amtal init --metadata cells_meta.tsv --h5 path --barcode barcode --reference hg38_cgs.npz \
    --out myproject --unit organoid --keep day --remove prep --group well
amtal check myproject/settings.toml
amtal benchmark myproject/settings.toml
```

What each command does, and what to do next: [Getting started](docs/getting-started.md).
