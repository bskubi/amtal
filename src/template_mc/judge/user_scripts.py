"""The contract for your own benchmark scripts ([benchmark] scripts; benchmark.run_scripts runs them). The built-in
metrics are not scripts: they are neighbour metrics of the engine (metrics.py), made from the roles or declared in the
settings. A script is a standalone program following the contract:

    python SCRIPT CONTEXT.json OUT.tsv          (a .py file runs with template-mC's Python; anything else must be
                                                 executable)

CONTEXT.json (written by the runner for each judged run, into <run>/benchmarks/):
  run          the run folder; cells   its cells.tsv (every cell: the cells table's columns, then status, calls,
               level, cluster, axis1..axisK = the embedding, and so on)
  axes         the embedding's column names
  id_columns   the columns naming a cell's calls ([data] h5 and dataset)
  split        the split column ([design] split)
  unit, condition, within_unit, between_unit, covariates, labels: the design roles ([benchmark]); empty when not set
  evaluate     split values of the judged cells; pool: split values of the cells that can be neighbours
  neighbours   k
  twins        {partition name: {"1": cells.tsv, "2": cells.tsv}}: the run made on each half of each partition
               ([benchmark] partitions), or null
OUT.tsv: tab-separated with a header and the columns benchmark, metric, value, n, note (n: cells judged; note:
free text, e.g. "skipped: ..."), and optionally category and target (equal, above or below; rows without a target
are listed in summary.tsv but not counted in categories.tsv). One row per metric; a benchmark that cannot apply
writes one row with an empty value and a note saying why. Any script, in any language, that follows this joins the
metrics.
"""
