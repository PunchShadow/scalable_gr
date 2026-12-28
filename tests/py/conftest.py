"""Make tools/ and tests/py/ importable without PYTHONPATH."""
import pathlib
import sys

import pytest

_TESTS = pathlib.Path(__file__).resolve().parent
for _path in (_TESTS.parents[1] / "tools", _TESTS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from helpers import SGR, is_stale, run_worker  # noqa: E402  (needs the path set above)


def _snapshot(design, init):
    """A snapshot after pattern routing in work/snap; kept until its writers change."""
    path = SGR / "work" / "snap" / f"{design}.{init}.snap"
    if is_stale(path, [SGR / "xplace_patch" / "0001-sgr-measurement.patch",
                       SGR / "src" / "core" / "snapshot.cpp"]):
        # rename only a complete file, so an interrupted run leaves nothing to reuse
        partial = path.with_suffix(".partial")
        run_worker(design, init=init, rrr_iters=0, snapshot_out=partial)
        partial.replace(path)
    return path


@pytest.fixture(scope="session")
def snap_ispd19_test3_z():
    """ispd19_test3 after stock pattern routing."""
    return _snapshot("ispd19_test3", "z")


@pytest.fixture(scope="session")
def snap_ispd18_test5_weak():
    """ispd18_test5 from the weak initial solution."""
    return _snapshot("ispd18_test5", "weak")
