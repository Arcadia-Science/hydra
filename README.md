# hydra

This repository accompanies the pub ["hydra: A sensor for the internal pathways of complex systems"](https://thestacks.org/publications/method-hydra/) (DOI: [10.57844/arcadia-3utq-negx](https://doi.org/10.57844/arcadia-3utq-negx)). It contains `hydra_jacobian`, a Python package implementing hydra, and the scripts that produce the data behind every figure in the pub.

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
- **Trained networks** (Parts 1 and 3): all 90 released checkpoints are included in `models/` (about 0.5 MB): `checkpoints/` holds the ReLU networks (widths 2, 4, 6, 8, 10, 12, 16, 24, 32, and 48) and `checkpoints_silu/` the SiLU networks (widths 2–24), five seeds each. The producers read them from there by default; set `HYDRA_MODELS` only to use another copy with the same layout.
- **Pub 1 data**: the outputs aren't archived separately because all of them regenerate from this repository: `make all-data` produces them, and `make pub-check` produces them and then checks every number the pub states. The producers write to `$HYDRA_OUTPUTS/pub1/<figure>/` (default `outputs/` in the repository).

## Reproducing the pub

```bash
make test        # unit and parity tests, about 1–2 min
make all-data    # every producer (Parts 1–3), from the checkpoints in models/
make pub-check   # make all-data, then check every number the pub states (tests/pub_claims_expected.json)
```

`make pub-check` takes about 17 min on an Apple M2 and checks 171 claims (175 after `make part3-floors`).

Part 2 (Figures 5–8, Table 1) can be verified in a few minutes with:

```bash
make part2-data && pytest tests/test_pub_claims.py tests/test_pub1_parity.py
```

The claims and parity checks for figures that haven't been generated yet are skipped. `make part1-data`, `make part2-data`, and `make part3-data` run one part at a time. `make part3-floors` computes the floor of every ablated Part 3 network (about 15 min); it is not part of `make all-data` or `make pub-check`, and its claims are skipped until it has run. The data behind each figure (CSV, NPZ, and JSON files) is the reproducibility target. The figures in the pub were drawn from these data, and every figure with data has a mockup drawn from them (`outputs/pub1/<figure>/mockups/`, SVG and PNG; panel letters as in the data files). See [`pub1/README.md`](pub1/README.md) for details.

`make lint` and `make typecheck` run ruff and mypy.

### Retraining

`pub1/part1_xnor/train.py` retrains the networks; nothing in `make` uses it. Retraining reproduces the released checkpoints bit for bit only on the reference platform: macOS arm64 with the package versions in `envs/dev.yml` (same stopping epoch and identical weights for ReLU and SiLU width 16, seed 0; checked both with Python from the conda `defaults` channel and with the conda-forge Python that `envs/dev.yml` installs). Float32 training depends on the torch version, the BLAS backend, and the CPU, so on other platforms training follows a different trajectory and yields different networks. For example, on Linux x86_64 with the same package versions, ReLU W = 16, seed 0 stops at epoch 451 instead of 622. The checkpoints shipped in `models/` are therefore the reference for every number in the pub. The test that retrains a network and checks its exact stopping epoch runs only on the reference platform.

### Regenerating the boolean networks

The Part 2 networks are built on the Arcadia Science boolean-network generator by David Mets. The parts of it the networks need, and the Phase 2 and Phase 3 generation scripts, are in `pub1/part2_boolean/generate_networks/`.

```bash
make networks    # Phase 2, then Phase 3 (which reads Phase 2's output), into outputs/pub1/networks/
```

This takes a few seconds. Besides the network and metadata files, it writes 58 intermediate sample files (NPZ, about 39 MB) that the Phase 3 scripts read; none of them are shipped. `tests/test_generate_networks.py` (part of `make test`) regenerates everything in a temporary directory and checks that each of the 39 shipped files in `src/hydra_jacobian/data/boolean_networks/` is byte-identical (SHA-256) to its regenerated copy. On macOS arm64, where they were generated, all 39 are byte-identical. On other platforms the network and metadata files are still byte-identical, but the five files of sample statistics (`validation*.json`, `cross_variant_summary.json`) differ slightly (the last bits of float32 means, and a sample or two of 10,000 on either side of a 0.5 threshold), so the test compares those to a tolerance. The three-input XOR networks (Figure 8) are not among these files: they are built directly in `hydra_jacobian.booleannet` (`xor_grouping_network`).

## Notation

Code uses the pub's one-letter names: `J` for Jacobians, `U` for unit-normalized Jacobians, `S` for S_ij matrices, `X` for inputs, `W` for weights or widths, and `A` for generic matrices. The linter's naming rule is relaxed for these names (`pyproject.toml`).

## Repository layout

- `src/hydra_jacobian/`: the package (Jacobians, S_ij, dW and the sampling floor, polytopes, modes, field stability, ablation, boolean networks, MLPs), with the Part 2 networks in `data/boolean_networks/`.
- `models/`: the 90 released checkpoints (Parts 1 and 3).
- `pub1/`: the data producers, one or more per figure, and the Part 2 network generation (`pub1/part2_boolean/generate_networks/`).
- `tests/`: unit tests, parity tests against fixtures from the original research code, and the pub's claims.
- `scripts/pub_claims_table.py`: writes `docs/pub_claims.md`, a table of every claim, from the producers' outputs.
- `scripts/provenance/`: how the test fixtures were generated (not runnable here).

## Citation

If you use this software, please cite the pub (DOI: [10.57844/arcadia-3utq-negx](https://doi.org/10.57844/arcadia-3utq-negx)). The citation metadata is in [`CITATION.cff`](CITATION.cff).

## License

MIT. See [`LICENSE`](LICENSE).
