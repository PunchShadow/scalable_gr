"""Make tools/ and tests/py/ importable without PYTHONPATH."""
import pathlib
import sys

_TESTS = pathlib.Path(__file__).resolve().parent
for _path in (_TESTS.parents[1] / "tools", _TESTS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
