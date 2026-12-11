# Reuse of the study's research code

- `src/pneumosurrogate/_path/`: the definitions called by the study's prediction path (landmarks, label surfaces, grid, pose, shape scores, mesh-free surfaces),
  copied definition by definition. Only these lines differ from the originals: imports inside functions that pointed to the research tree or to TotalSegmentator now import the
  package copies, and one constant holding a local folder was set to None (not read by the copied code).
- `src/pneumosurrogate/_research/` and `_selection.py`: the CT checks (criteria 1.1, 1.2, 1.4) used as cautions.
- In all copies the code is unchanged except for the lines named in this file; comments and docstrings were removed. `REUSE_vendor.csv` lists, for every definition, its source (neutral name), the source file's
  sha256, the line range and the sha256 of the copied text.
- `src/pneumosurrogate/predict.py` is the prediction path itself, with the changes listed in its docstring.
- Five string literals were translated from Japanese to English, without changing the computation: the error messages in `load_labelmap`
  (in `_path/_qpm.py` and `_research/_vpm.py`) and in `mesh_grid`, the rule label in `deface_region`, and `CRITERIA_VERSION` (now the version name only).
  The rows of `REUSE_vendor.csv` for these definitions say so.
