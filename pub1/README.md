# Pub 1 data

How to reproduce the data behind the pub's figures. Each figure has one data producer; two extra producers (`fig6_data/export_duplicate_ablation.py`, `fig10_11_12_data/export_orthogonal_overturn.py`) check statements in the text that no figure shows. Each figure also has a plot step (`fig2_plot.py`, `fig3_plot.py`, `fig4_plot.py`, `fig5_plot.py`, `fig9_plot.py`, and `plot.py` in the Fig 6, 7, 8, and 10–12 folders) that draws a mockup from the exported data only; `make` runs it after the producer.

Run from the repository root with `make part1-data`, `make part2-data`, `make part3-data`, or `make all-data`. Parameters are constants in each producer, and each producer's module docstring describes what it reads and writes.

Each producer writes its data, a `manifest.json` (file hashes, environment, and configuration), and a `claims.json` (every number the pub states from that figure) to `$HYDRA_OUTPUTS/pub1/<figure>/`, and copies the manifest to `pub1/manifests/` (or to `$HYDRA_MANIFESTS`, if set).

Inputs: the Part 1 and Part 3 producers read the 90 released checkpoints in `models/` (or `$HYDRA_MODELS`). `pub1/part1_xnor/train.py` can retrain them, but no producer or make target does. The Part 2 producers read the boolean networks shipped in `src/hydra_jacobian/data/boolean_networks/` (or `$HYDRA_BOOLNET_DATA`).
