# Boolean networks

The network files used by the Part 2 producers (Figures 5–8 and Table 1), included in full. `redundancy_phase2/` and `redundancy_phase3/` hold each network as a JSON file, plus the metadata files that give each network's target node.

They were generated with Arcadia's internal boolean-network generator at commit b2df955 (b2df955955fec65078e7cac23c161cabee1dd9bc) and are included unchanged.

`hydra_jacobian.config.boolnet_data_root()` points here by default (through `importlib.resources`, so an installed package finds them too). To use another copy, set `HYDRA_BOOLNET_DATA` to a directory with the same layout.
