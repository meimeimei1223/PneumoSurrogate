# Environment

- Python >= 3.9; dependencies in pyproject.toml (numpy, scipy, nibabel, scikit-image). Tested with Python 3.11.15, numpy 2.4.4, scipy 1.17.1, nibabel 5.4.2,
  scikit-image 0.26.0 on Linux.
- Memory: up to about 5.9 GB for a whole-body CT; time about 55 s per CT (median of the checks, without the cautions).
- Tests: `pip install .[test]` then `pytest tests/`.
