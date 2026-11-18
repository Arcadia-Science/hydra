"""Suite-wide setup: test runs write only to temporary directories.

Producers copy each manifest into pub1/manifests/ (tracked); during tests that copy goes to a temporary
directory instead ($HYDRA_MANIFESTS). The hashes of all tracked files are recorded at the start of the session
so tests/test_zz_tracked_files.py can check that the suite modified none of them.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import pytest

from hydra_jacobian.config import REPO_ROOT

TRACKED_BEFORE = pytest.StashKey[dict[str, str] | None]()


def tracked_file_hashes() -> dict[str, str] | None:
    """SHA-256 of every git-tracked file ("missing" if deleted); None outside a git checkout."""
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=REPO_ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    hashes = {}
    for name in out.decode().split("\0"):
        if name:
            p = Path(REPO_ROOT, name)
            hashes[name] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "missing"
    return hashes


def pytest_configure(config: pytest.Config) -> None:
    os.environ["HYDRA_MANIFESTS"] = tempfile.mkdtemp(prefix="hydra_jacobian_manifests_")
    config.stash[TRACKED_BEFORE] = tracked_file_hashes()
