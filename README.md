# scalable-gr

C++17/CUDA sweep-sharing maze router and the Python tools that measure it
against Xplace's GAMER. Design: `docs/superpowers/specs/`.

## Build and test

```bash
source env.sh
cmake -S . -B build -G Ninja
cmake --build build -j 28
ctest --test-dir build --output-on-failure
$SGR_PY -m pytest -q          # GPU tests are skipped by default
$SGR_PY -m pytest -q -m gpu   # GPU tests only
```

`work/` is an untracked symlink to the large-file area
(`/disk_249a/PunchShadow/gr/results/scalable-gr/`).
