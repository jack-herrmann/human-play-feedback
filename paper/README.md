# paper/

`figure_specs/<figure_id>.figure.json` are `figure_spec` records: axes, series, points and
intervals as data. They are produced by `humanplay offline paper-spec` and carry
`evidence_scope` so a reader can tell what the numbers are. This repository contains no
plotting code; rendering a figure from a spec is a separate, later step.

[`MANIFEST.md`](MANIFEST.md) lists every figure and table with links to its figure spec, its
source JSON and the script that builds it (`manifest.json` is the machine-readable form).
The current specs are built from `experiments/paper_spec/manuscript_values.json`; every value in
them is `manuscript_reported` (copied from the manuscript, not computed from the example archive
or from a run). `figure_specs/hse-manuscript.values.json` lists each value with that label.
