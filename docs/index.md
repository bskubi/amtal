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

## Where to look

| you want to | read |
|---|---|
| run AMTAL on your own cells for the first time | [Install](install.md), [Getting started](getting-started.md) |
| tell it which differences are technical and which are biology | [Describing your experiment](experiment.md) |
| build region sets from annotations | [The feature tree](feature-tree.md), [Region builders](region-builders.md) |
| compare settings and judge the embeddings | [Sweeps](sweeps.md), [Benchmarks](benchmarks.md), [The atlas](atlas.md) |
| cluster the embedding you chose | [Leiden clustering](leiden.md) |
| look up a command, a setting or an output file | [Commands](commands.md), [Settings](settings.md), [Outputs](outputs.md) |
| look up a word | [Terms](terms.md) |
| follow the maths | [The method](method.md), [The method's headway](headway.md) |
| read the code | [ARCHITECTURE.md](architecture.md) (its layers, the stages and one line per module), [Stages](stages.md), [Tours of the code](tours.md) |

```{toctree}
:caption: Start
:maxdepth: 1
:hidden:

install
getting-started
commands
terms
```

```{toctree}
:caption: Your data
:maxdepth: 1
:hidden:

experiment
checking
feature-tree
region-builders
bed-files
genome-partitions
```

```{toctree}
:caption: Judging and choosing
:maxdepth: 1
:hidden:

benchmarks
sweeps
atlas
holdout
leiden
attribution
```

```{toctree}
:caption: Reference
:maxdepth: 1
:hidden:

settings
stages
outputs
```

```{toctree}
:caption: How it works
:maxdepth: 1
:hidden:

method
adaptive-windows
headway
tours
architecture
```
