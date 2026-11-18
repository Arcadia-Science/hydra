# hydra

This repository accompanies the pub "hydra: A sensor for redundancy in complex systems" ([PUB LINK]). It contains `hydra_jacobian`, a Python package implementing hydra, and the scripts that produce the data behind every figure in the pub.

## What hydra measures

hydra reads a system only at its boundary: for each input, it computes the Jacobian of the output with respect to the input, without access to the system's internals. From those Jacobians it measures how inputs are routed. The pairwise similarity S_ij of two inputs' Jacobians shows whether they share a computational pathway, the modes of the Jacobian direction distribution count how many distinct pathways exist, and the Wasserstein distance dW between S_ij distributions, compared to a sampling floor, shows whether two systems (for example, a network with and without a redundant pathway) route inputs differently. The pub applies this to multilayer perceptrons trained on XNOR, to boolean networks with and without redundant pathways, and to single-unit ablations.

## Environment

The pub's data were produced on macOS 26.5 (arm64, Apple M2, CPU only) with:

| Package | Version |
|---|---|
| Python | 3.13.13 |
| torch | 2.12.0 |
| numpy | 2.4.4 |
| scipy | 1.17.1 |
| matplotlib | 3.10.9 |
| pandas | 3.0.5 |
| pytest | 9.0.3 |
| pytest-cov | 7.1.0 |
| ruff | 0.15.15 |
| mypy | 2.1.0 |

To recreate this environment with conda, run the following from the repository root:

```bash
conda env create -n hydra-jacobian -f envs/dev.yml
conda activate hydra-jacobian
```

`envs/dev.yml` pins every package above and installs `hydra_jacobian` in editable mode. Without conda, `pip install -e ".[dev]"` installs the package with compatible (not pinned) versions.

## Data

- **Boolean networks** (Part 2) are included in full in `src/hydra_jacobian/data/boolean_networks/` and installed with the package. They were generated with Arcadia's internal boolean-network generator at commit b2df955. Set `HYDRA_BOOLNET_DATA` only to use another copy.
- **Trained networks** (Parts 1 and 3): the 90 checkpoints are on Zenodo ([ZENODO DOI]). Download and extract them, then set `HYDRA_MODELS` to the extracted folder, which holds `checkpoints/` (ReLU) and `checkpoints_silu/` (SiLU):

  ```bash
  export HYDRA_MODELS=/path/to/hydra_checkpoints
  ```

- **Pub 1 data**: the outputs of every producer are on Zenodo ([ZENODO DOI]). The producers write to `$HYDRA_OUTPUTS/pub1/<figure>/` (default `outputs/` in the repository). To check the pub's numbers against the archived outputs without regenerating them, set `HYDRA_OUTPUTS` to the extracted folder (the one that contains `pub1/`) and run `pytest tests/test_pub_claims.py`.

## Reproducing the pub

```bash
make test        # unit and parity tests, about 1–2 min; checkpoint tests skip unless HYDRA_MODELS is set
make all-data    # every producer (Parts 1–3); needs HYDRA_MODELS
make pub-check   # make all-data, then check every number the pub states (tests/pub_claims_expected.json)
```

With `HYDRA_MODELS` set, `make pub-check` takes about 15 min on an Apple M2 and checks 170 claims. `make part1-data`, `make part2-data`, and `make part3-data` run one part at a time. The data behind each figure (CSV, NPZ, and JSON files) is the reproducibility target. The figures in the pub were drawn from these data, and `plot.py` mockups exist only for Figures 6, 7, 8, and 10–12. See [`pub1/README.md`](pub1/README.md) for details.

`make lint` and `make typecheck` run ruff and mypy.

### Retraining

`pub1/part1_xnor/train.py` retrains the networks (`make part1-data` uses it for the ReLU width-32 networks that Figure 4c needs). In the environment above, retraining reproduces the released checkpoints bit for bit (same stopping epoch and identical weights for ReLU and SiLU width 16, seed 0); this was checked both with Python from the conda `defaults` channel and with the conda-forge Python that `envs/dev.yml` installs. Float32 training depends on the torch version, the BLAS backend, and the CPU, so on other platforms retrained networks will differ slightly. To reproduce the pub's numbers, use the released checkpoints.

## Notation

Code uses the pub's one-letter names: `J` for Jacobians, `U` for unit-normalized Jacobians, `S` for S_ij matrices, `X` for inputs, `W` for weights or widths, and `A` for generic matrices. The linter's naming rule is relaxed for these names (`pyproject.toml`).

## Repository layout

- `src/hydra_jacobian/`: the package (Jacobians, S_ij, dW and the sampling floor, polytopes, modes, field stability, ablation, boolean networks, MLPs), with the Part 2 networks in `data/boolean_networks/`.
- `pub1/`: the data producers, one or more per figure.
- `tests/`: unit tests, parity tests against fixtures from the original research code, and the pub's claims.
- `scripts/pub_claims_table.py`: writes `docs/pub_claims.md`, a table of every claim, from the producers' outputs.
- `scripts/provenance/`: how the test fixtures were generated (not runnable here).

## License

MIT. See [`LICENSE`](LICENSE).
