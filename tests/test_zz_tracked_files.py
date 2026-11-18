"""Runs last (file name order): the suite must not modify any git-tracked file."""

import pytest

from tests.conftest import TRACKED_BEFORE, tracked_file_hashes


def test_no_tracked_file_modified(request):
    before = request.config.stash[TRACKED_BEFORE]
    if before is None:
        pytest.skip("not a git checkout")
    after = tracked_file_hashes()
    assert after is not None
    changed = sorted(name for name in before if after.get(name) != before[name])
    assert not changed, f"tracked files modified during the test run: {changed}"
