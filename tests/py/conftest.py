"""Make tools/ and tests/py/ importable without PYTHONPATH."""
import pathlib
import sys

import pytest

_TESTS = pathlib.Path(__file__).resolve().parent
for _path in (_TESTS.parents[1] / "tools", _TESTS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from helpers import SGR, run_worker  # noqa: E402  (needs the path set above)


@pytest.fixture(scope="session")
def snap_ispd19_test3_z():
    """Snapshot of ispd19_test3 after stock pattern routing; generated once and kept."""
    path = SGR / "work" / "snap" / "ispd19_test3.z.snap"
    if not path.exists():
        # rename only a complete file, so an interrupted run leaves nothing to reuse
        partial = path.with_suffix(".partial")
        run_worker("ispd19_test3", init="z", rrr_iters=0, snapshot_out=partial)
        partial.rename(path)
    return path
