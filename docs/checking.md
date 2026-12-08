# Checking a setup

`amtal check SETTINGS` finds a setup's problems before anything long starts. It reads the settings, the cells table, a sample of the h5 files, the reference and the region-set files, and reports every problem it finds in one pass. It writes nothing. Each line of its report is OK, NOTE, WARN or FAIL. The command exits with status 1 if anything failed.

| check | what it looks at |
|---|---|
| settings | the file loads: every setting known and of the right type |
| files | the reference, the cells table, the region sets (a tree's source files or `[data] region_sets`) and the `[benchmark]` files exist |
| cells | the cells table reads (columns, split and fold values, no repeated cell); cells by split and train cells by fold |
| h5 files | every h5 file exists; for 40 sampled cells, spread over the files, the calls dataset exists with columns `chr`, `pos`, `c`, `t`, and at least `min_reference_match` of their rows land on reference CGs |
| position base | the share of positions exactly on a CG's C counting from 0 and from 1; FAIL, naming the value to set, when the other base fits better by 20 points or more (the run's own check accepts a call on the C or one after, so a base that is off by one can pass it) |
| design | the correction can be fitted (removed factors can be told apart from kept ones); WARN for combinations of kept and removed factors with train cells in one fold only |
| sizes | `pseudogroups` and `[outputs] clusters` are at most the train cells |
| region sets | per source (or region-set file): its labels and the share of the reference's CGs they cover; WARN under 1% of CGs or over 1,000 labels; a NOTE when the default genome blocks are used |
| benchmark | every role, given or inferred; FAIL for role columns missing from the cells table or no cells to judge; WARN where the design and the roles disagree |
| disk | free space where the store goes |
