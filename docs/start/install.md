# Install

telescopic needs Python 3.11 or newer, NumPy, SciPy and threadpoolctl. Install telescopic
and its optional dependencies from PyPI:

```bash
pip install "telescopic[all]"
```

`pip install .` in a clone of the repository installs the checked-out source, such as the development version on `main`.

The extras are `plot` (matplotlib, for the plots), `progress` (tqdm, for progress
bars), `parallel` (cloudpickle, which sends functions defined in a notebook to worker
processes), `pandas` (summaries as data frames), `arviz` (the ordinary chains of a
result exported to ArviZ 1.0 or newer, which needs Python 3.12 and NumPy 2) and `all`.
The extra `stan` (BridgeStan, for the Stan models of the
[test suite](../guide/test-suite.md)) is not in `all`, since it also needs a C++ compiler.
