# Third-party components

- **TotalSegmentator 2.18** (Apache-2.0): not included and not a dependency. Its labels are inputs. The label-number table `class_map` for the tasks read by the package
  is copied in `src/pneumosurrogate/_research/_ts_class_map.py` (values unchanged).
- **NumPy, SciPy, scikit-image** (BSD-3-Clause) and **NiBabel** (MIT): runtime dependencies (pyproject.toml).
- **Training data:** FDG-PET-CT-Lesions (The Cancer Imaging Archive; CC BY 4.0). The package holds only the fitted model (arrays derived from the training CTs and FE results), no images,
  labels or case identifiers. Follow the dataset's terms when using derived data.
- **Research code of the study:** copied into `src/pneumosurrogate/_path`, `_research` and `_selection.py` without changing the code (REUSE.md, REUSE_vendor.csv).
