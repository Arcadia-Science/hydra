"""
Adapted from the Arcadia Science boolean-network generator by David Mets (not yet publicly released), commit b2df955.

Network class for specifying boolean network architectures.
"""

import json
from pathlib import Path
from typing import Any


class Network:
    """
    Boolean network specification.

    A network consists of n nodes where each node either:
    - Has no parents (input node)
    - Computes a boolean function of its parent nodes

    Attributes:
        n: Total number of nodes
        parents: List of parent indices for each node (empty list for inputs)
        rules: List of rule specifications (None for input nodes)
        adjacency_matrix: (n, n) binary matrix where [i,j]=1 means i->j
    """

    def __init__(
        self,
        n: int,
        parents: list[list[int]] | None = None,
        rules: list[dict[str, Any] | None] | None = None,
    ):
        """
        Initialize network.

        Args:
            n: Number of nodes
            parents: List of parent lists for each node (None creates all inputs)
            rules: List of rule dicts (None creates all inputs)

        Example:
            >>> net = Network(
            ...     n=5,
            ...     parents=[[], [], [0, 1], [2], [2, 3]],
            ...     rules=[None, None, {'type': 'AND'}, {'type': 'OR'}, {'type': 'XOR'}]
            ... )
        """
        self.n = n

        if parents is None:
            # Default: all nodes are inputs
            self.parents: list[list[int]] = [[] for _ in range(n)]
        else:
            if len(parents) != n:
                raise ValueError(f"parents must have length {n}, got {len(parents)}")
            self.parents = parents

        if rules is None:
            # Default: all nodes are inputs (no rules)
            self.rules: list[dict[str, Any] | None] = [None for _ in range(n)]
        else:
            if len(rules) != n:
                raise ValueError(f"rules must have length {n}, got {len(rules)}")
            self.rules = rules

        # Validate
        self._validate()

        # Compute adjacency matrix
        self.adjacency_matrix = self._compute_adjacency()

    def _validate(self) -> None:
        """Validate network specification."""
        for i, (parent_list, rule) in enumerate(zip(self.parents, self.rules)):
            # Check parent indices are valid
            for p in parent_list:
                if not (0 <= p < self.n):
                    raise ValueError(f"Node {i}: parent {p} out of range [0, {self.n})")
                if p >= i:
                    raise ValueError(
                        f"Node {i}: parent {p} must be < {i} (feedforward only)"
                    )

            # Check rule consistency
            if len(parent_list) == 0:
                if rule is not None:
                    raise ValueError(f"Node {i}: input node cannot have a rule")
            else:
                if rule is None:
                    raise ValueError(f"Node {i}: non-input node must have a rule")
                if "type" not in rule:
                    raise ValueError(f"Node {i}: rule must have 'type' field")

    def _compute_adjacency(self) -> list[list[int]]:
        """
        Compute adjacency matrix.

        Returns:
            (n, n) matrix where [i,j]=1 means edge from i to j
        """
        adj = [[0 for _ in range(self.n)] for _ in range(self.n)]
        for j, parent_list in enumerate(self.parents):
            for i in parent_list:
                adj[i][j] = 1
        return adj

    def to_dict(self) -> dict[str, Any]:
        """
        Convert network to dictionary (for JSON serialization).

        Returns:
            Dict with keys: n, parents, rules, adjacency_matrix
        """
        return {
            "n": self.n,
            "parents": self.parents,
            "rules": self.rules,
            "adjacency_matrix": self.adjacency_matrix,
        }

    def to_json(self, filepath: Path) -> None:
        """
        Save network to JSON file.

        Args:
            filepath: Output file path
        """
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Network":
        """
        Create network from dictionary.

        Args:
            d: Dict with keys: n, parents, rules

        Returns:
            Network instance
        """
        return cls(n=d["n"], parents=d["parents"], rules=d["rules"])

    @classmethod
    def from_json(cls, filepath: Path) -> "Network":
        """
        Load network from JSON file.

        Args:
            filepath: Input file path

        Returns:
            Network instance
        """
        with open(filepath) as f:
            d = json.load(f)
        return cls.from_dict(d)

    def __eq__(self, other: object) -> bool:
        """Check equality based on specification."""
        if not isinstance(other, Network):
            return False
        return (
            self.n == other.n
            and self.parents == other.parents
            and self.rules == other.rules
        )

    def input_indices(self) -> list[int]:
        """Return indices of input nodes (nodes with no parents)."""
        return [i for i, p in enumerate(self.parents) if len(p) == 0]

    def compute_order(self) -> list[int]:
        """
        Return topological ordering of nodes for computation.

        Returns:
            List of node indices in computation order
        """
        # Simple topological sort
        in_degree = [len(p) for p in self.parents]
        queue = [i for i, deg in enumerate(in_degree) if deg == 0]
        order = []

        while queue:
            # Process nodes with no remaining dependencies
            node = queue.pop(0)
            order.append(node)

            # Update children
            for j, parent_list in enumerate(self.parents):
                if node in parent_list:
                    in_degree[j] -= 1
                    if in_degree[j] == 0:
                        queue.append(j)

        if len(order) != self.n:
            raise ValueError("Network has cycles (not a valid DAG)")

        return order
