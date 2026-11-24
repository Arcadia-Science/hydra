"""Evaluate boolean-network systems with continuous gate relaxations in PyTorch.

Canonical source(s) in the original research code:
  - scripts/tier2/torch_boolnet.py  — PyTorch port of the forward pass of Arcadia's internal boolean-network generator (commit b2df955), piecewise-linear gates
  - scripts/tier2/torch_boolnet_pwl.py  — piecewise-linear gates (min / max / |a - b| / mean)
  - scripts/tier2/stage_a_phase2_autograd_f64.py  — substrate dispatch, MEAN, forward, Part 2 Jacobians
  - scripts/tier2/stage_c_ablation.py:55 network_forward_ablate  — pathway ablation hook
  - scripts/tier2/stage_m_xor_grouping.py:60 build  — three-input XOR networks
  - External: the generator  — network specs, JSON (included in hydra_jacobian/data/boolean_networks/)

Pub 1 Methods reference: (Part 2) "Network family", "Continuous relaxations", "Three-input XOR
  networks", "Analyses of boolean networks: Jacobian extraction", "Pathway ablation".

Status: PORTED (from scripts/tier2/torch_boolnet.py, torch_boolnet_pwl.py,
stage_a_phase2_autograd_f64.py, stage_c_ablation.py, stage_m_xor_grouping.py).

Relaxations (substrate):
  pwl     AND = min, OR = max, XOR = iterated |a - b|, MEAN = arithmetic mean. Used for all
          polytope results.
  smooth  s(x) = sigmoid(clip(6 (x - 0.5) / T, -50, 50)); AND = prod s_T; OR = 1 - prod(1 - s_1)
          (inner temperature always 1, as the numpy generator); XOR: r = s_T(x_1), then
          r = r + s - 2 r s for each further parent; MEAN = arithmetic mean of the raw parent values.
          T = 1.0 in the pub.

Behavior changes vs. the original research code:
  - Jacobians use hydra_jacobian.jacobian.jacobians (torch.func.vmap(jacrev)) instead of a per-input
    torch.autograd.functional.jacobian loop. Checked on every Phase 2 / Phase 3 network and the
    three XOR networks, both substrates, intact and with each pathway ablated, at the 2,000 pub
    inputs: max |difference| 0.0 for pwl and 3.6e-15 for smooth; outputs identical
    (tests/test_cited_checks.py; all 2,000 inputs in tests/test_booleannet.py).
  - Rule types other than AND, OR, XOR, MEAN raise ValueError. THRESHOLD (torch_boolnet) and
    IDENTITY (torch_boolnet_pwl) are not ported: no pub-1 network uses them.
  - Ablation takes {node: value} (one or more nodes); the originals took one node.
  - Targets are read from the generator's metadata files (or passed explicitly) instead of a
    per-script TARGET_MAP / TARGET_NODE constant.
  - Network data are located through hydra_jacobian.config.boolnet_data_root() instead of a hard-coded path.
  - Dead filtering is not done here (stage_a_phase2_autograd_f64.extract_jacobians dropped
    ||J|| < 1e-10 rows before restricting to causal columns). Non-causal columns are identically 0,
    so the norm is the same either way; callers filter with
    hydra_jacobian.similarity.unit_jacobians(J, dead_threshold=1e-10).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from hydra_jacobian.config import boolnet_data_root
from hydra_jacobian.jacobian import jacobians as _jacobians

SUBSTRATES = ("pwl", "smooth")
RULES = ("AND", "OR", "XOR", "MEAN")
_COMBINERS = {"mean": "MEAN", "or": "OR"}


@dataclass(frozen=True, eq=False)
class BooleanNetwork:
    """A boolean network in generator format: node i has parents[i] and rules[i] (None for inputs).

    Inputs are the nodes with no parents, in node order; input j of a draw X[:, j] feeds the j-th
    input node. `target` is the output node whose Jacobian is analysed.
    """

    name: str
    parents: tuple[tuple[int, ...], ...]
    rules: tuple[str | None, ...]
    target: int
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.parents) != len(self.rules):
            raise ValueError("parents and rules must have the same length")
        for i, (ps, r) in enumerate(zip(self.parents, self.rules)):
            if (len(ps) == 0) != (r is None):
                raise ValueError(f"node {i}: inputs have no rule and computed nodes need one")
            if r is not None and r not in RULES:
                raise ValueError(f"node {i}: unsupported rule {r!r}; supported: {RULES}")
        if not 0 <= self.target < self.n or not self.parents[self.target]:
            raise ValueError(f"target {self.target} is not a computed node")
        self.order  # validates acyclicity

    @property
    def n(self) -> int:
        return len(self.parents)

    @property
    def input_nodes(self) -> list[int]:
        return [i for i, p in enumerate(self.parents) if not p]

    @property
    def n_inputs(self) -> int:
        return len(self.input_nodes)

    @property
    def order(self) -> list[int]:
        """Topological order (Kahn, FIFO queue seeded with the input nodes), as the originals."""
        remaining = [len(p) for p in self.parents]
        queue = [i for i, d in enumerate(remaining) if d == 0]
        order: list[int] = []
        while queue:
            node = queue.pop(0)
            order.append(node)
            for j, ps in enumerate(self.parents):
                if node in ps:
                    remaining[j] -= 1
                    if remaining[j] == 0:
                        queue.append(j)
        if len(order) != self.n:
            raise ValueError(f"{self.name}: network has a cycle")
        return order

    def causal_inputs(self, target: int | None = None) -> list[int]:
        """Positions in input_nodes (not node ids) of inputs with a directed path to the target."""
        t = self.target if target is None else target
        children: dict[int, list[int]] = {i: [] for i in range(self.n)}
        for j, ps in enumerate(self.parents):
            for p in ps:
                children[p].append(j)

        def reaches(src: int) -> bool:
            seen, stack = set(), [src]
            while stack:
                cur = stack.pop()
                if cur == t:
                    return True
                if cur not in seen:
                    seen.add(cur)
                    stack.extend(children[cur])
            return False

        return [k for k, node in enumerate(self.input_nodes) if reaches(node)]

    def to_dict(self) -> dict[str, Any]:
        """Generator-format dict (n, parents, rules, adjacency_matrix A[parent][child])."""
        adj = [[0] * self.n for _ in range(self.n)]
        for child, ps in enumerate(self.parents):
            for p in ps:
                adj[p][child] = 1
        return {"n": self.n, "parents": [list(p) for p in self.parents],
                "rules": [None if r is None else {"type": r} for r in self.rules], "adjacency_matrix": adj}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], target: int, name: str = "", meta: Mapping[str, Any] | None = None
                  ) -> BooleanNetwork:
        """From a generator-format dict (as stored in the JSON files)."""
        rules = tuple(None if r is None else str(r["type"]).upper() for r in d["rules"])
        net = cls(name=name, parents=tuple(tuple(p) for p in d["parents"]), rules=rules, target=target,
                  meta=dict(meta or {}))
        if "n" in d and d["n"] != net.n:
            raise ValueError(f"{name}: n = {d['n']} but {net.n} nodes listed")
        return net


def _parse_name(name: str) -> tuple[str, str, str, str]:
    """'phase2_AND_mean_N2' -> ('phase2', 'AND', 'MEAN', 'N2')."""
    parts = name.split("_", 3)
    if len(parts) != 4 or parts[2] not in _COMBINERS:
        raise ValueError(f"cannot parse network name {name!r} (expected phase<k>_<G>_<mean|or>_<variant>)")
    return parts[0], parts[1].upper(), _COMBINERS[parts[2]], parts[3]


def load_network(name: str, root: Path | str | None = None, target: int | None = None) -> BooleanNetwork:
    """Load a generator network, e.g. load_network("phase2_AND_mean_N2").

    The JSON is read from <root>/redundancy_<phase>/<name>.json (root defaults to
    hydra_jacobian.config.boolnet_data_root()). The target node comes from `target` if given, else from the
    entry in that directory's *metadata*.json files matching the name's gate, combiner, and
    variant (that entry is kept as `meta`). Raises if no unique entry matches.
    """
    phase, gate, combiner, variant = _parse_name(name)
    folder = Path(root if root is not None else boolnet_data_root()) / f"redundancy_{phase}"
    d = json.loads((folder / f"{name}.json").read_text())
    matches = []
    for mpath in sorted(folder.glob("*metadata*.json")):
        entries = json.loads(mpath.read_text())
        for e in entries.get("networks", []) if isinstance(entries, dict) else []:
            if (e.get("G_type"), e.get("combiner_type"), e.get("variant")) == (gate, combiner, variant):
                matches.append(e)
    meta = matches[0] if len(matches) == 1 else {}
    if target is None:
        if len(matches) != 1:
            raise ValueError(f"{name}: {len(matches)} metadata entries match; pass target explicitly")
        target = int(meta["target_node"])
    return BooleanNetwork.from_dict(d, target=target, name=name, meta=meta)


def xor_grouping_network(grouping: str, n_noise: int = 4) -> BooleanNetwork:
    """Three-input parity with a given grouping, as stage_m_xor_grouping.build (pub: Three-input XOR networks).

    Nodes: inputs x0-x2 = 0-2, inner XOR = 3, target XOR = 4, then n_noise noise inputs.
      "A": XOR(XOR(x0, x1), x2)   pwl ||x0 - x1| - x2|
      "B": XOR(x0, XOR(x1, x2))   pwl |x0 - |x1 - x2||
      "C": XOR(XOR(x0, x2), x1)   pwl ||x0 - x2| - x1|
    """
    groupings = {"A": ([0, 1], [3, 2]), "B": ([1, 2], [0, 3]), "C": ([0, 2], [3, 1])}
    if grouping not in groupings:
        raise ValueError(f"grouping must be one of {sorted(groupings)}, got {grouping!r}")
    inner, outer = groupings[grouping]
    parents = [[], [], [], inner, outer] + [[] for _ in range(n_noise)]
    rules: list[str | None] = [None, None, None, "XOR", "XOR"] + [None] * n_noise
    return BooleanNetwork(name=f"xor3_{grouping}", parents=tuple(tuple(p) for p in parents), rules=tuple(rules),
                          target=4, meta={"grouping": grouping})


def _sigmoid(x: torch.Tensor, temperature: float) -> torch.Tensor:
    return torch.sigmoid(torch.clamp(x / temperature, -50.0, 50.0))


def _rule(rule: str, inputs: torch.Tensor, substrate: str, temperature: float) -> torch.Tensor:
    """(n_samples, n_parents) -> (n_samples,)."""
    if rule == "MEAN":
        return inputs.mean(dim=1)
    if substrate == "pwl":
        if rule == "AND":
            return torch.min(inputs, dim=1).values
        if rule == "OR":
            return torch.max(inputs, dim=1).values
        result = inputs[:, 0]
        for i in range(1, inputs.shape[1]):
            result = torch.abs(result - inputs[:, i])
        return result
    scaled = (inputs - 0.5) * 6.0
    if rule == "AND":
        return torch.prod(_sigmoid(scaled, temperature), dim=1)
    if rule == "OR":
        return 1.0 - torch.prod(1.0 - _sigmoid(scaled, 1.0), dim=1)
    sig = _sigmoid(scaled, temperature)
    result = sig[:, 0]
    for i in range(1, sig.shape[1]):
        b = sig[:, i]
        result = result + b - 2.0 * result * b
    return result


def forward(
    net: BooleanNetwork,
    X: torch.Tensor,
    substrate: str = "pwl",
    ablate: Mapping[int, float] | None = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Differentiable forward pass. X: (n_samples, n_inputs) tensor; returns (n_samples, n) node values.

    ablate: {node: value}. After the node is computed its value is replaced by the constant (float64),
    so downstream nodes see the constant and no gradient flows through the node (pub: Pathway ablation).
    """
    if substrate not in SUBSTRATES:
        raise ValueError(f"substrate must be one of {SUBSTRATES}, got {substrate!r}")
    ablate = dict(ablate or {})
    for node in ablate:
        if not 0 <= node < net.n or not net.parents[node]:
            raise ValueError(f"cannot ablate node {node}: not a computed node")
    n_samples = X.shape[0]
    values: list[torch.Tensor | None] = [None] * net.n
    for col, node in enumerate(net.input_nodes):
        values[node] = X[:, col]
    for node in net.order:
        ps = net.parents[node]
        if not ps:
            continue
        rule = net.rules[node]
        assert rule is not None
        parent_values = torch.stack([values[p] for p in ps], dim=1)  # type: ignore[misc]
        values[node] = _rule(rule, parent_values, substrate, temperature)
        if node in ablate:
            values[node] = torch.full((n_samples,), float(ablate[node]), dtype=torch.float64)
    return torch.stack(values, dim=1)  # type: ignore[arg-type]


def _check_inputs(net: BooleanNetwork, X: np.ndarray | torch.Tensor) -> torch.Tensor:
    X_t = torch.as_tensor(X, dtype=torch.float64)
    if X_t.ndim != 2 or X_t.shape[1] != net.n_inputs:
        raise ValueError(f"{net.name}: X must have shape (N, {net.n_inputs}), got {tuple(X_t.shape)}")
    return X_t


def outputs(
    net: BooleanNetwork,
    X: np.ndarray | torch.Tensor,
    substrate: str = "pwl",
    ablate: Mapping[int, float] | None = None,
    target: int | None = None,
    temperature: float = 1.0,
) -> np.ndarray:
    """Target-node values at each row of X, float64 (N,)."""
    X_t = _check_inputs(net, X)
    t = net.target if target is None else target
    with torch.no_grad():
        return forward(net, X_t, substrate, ablate, temperature)[:, t].numpy()


def jacobians(
    net: BooleanNetwork,
    X: np.ndarray | torch.Tensor,
    substrate: str = "pwl",
    causal_only: bool = True,
    ablate: Mapping[int, float] | None = None,
    target: int | None = None,
    temperature: float = 1.0,
    chunk: int | None = None,
) -> np.ndarray:
    """d target / d inputs at each row of X, float64, (N, 1, n_causal) or (N, 1, n_inputs).

    Via hydra_jacobian.jacobian.jacobians (vmap + jacrev). Dead rows are kept; filter them downstream with
    hydra_jacobian.similarity.unit_jacobians(J, dead_threshold=1e-10) (pub value for boolean networks).
    """
    X_t = _check_inputs(net, X)
    t = net.target if target is None else target

    def f(x: torch.Tensor) -> torch.Tensor:
        return forward(net, x.unsqueeze(0), substrate, ablate, temperature)[0, t]

    J = _jacobians(f, X_t, chunk=chunk)
    if causal_only:
        J = J[:, :, net.causal_inputs(t)]
    return J


def corners(net: BooleanNetwork, causal: Sequence[int] | None = None, noise_value: float = 0.0) -> np.ndarray:
    """All 0/1 assignments of the causal inputs (itertools.product order), other inputs = noise_value.

    Shape (2^k, n_inputs). Used for truth tables (pub: Truth tables).
    """
    import itertools

    c = list(net.causal_inputs() if causal is None else causal)
    grid = np.array(list(itertools.product([0.0, 1.0], repeat=len(c))))
    X = np.full((len(grid), net.n_inputs), float(noise_value))
    X[:, c] = grid
    return X
