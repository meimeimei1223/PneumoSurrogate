# Verify Table 1 and the paired confidence intervals

The 2026-12-30 (L5 boundary first) analysis evaluates both inputs in all 194 individuals. Each fold used a model fitted to the other 193 individuals. Errors are distances from the FEM reference at the same anterior wall points, averaged first within each individual and then across individuals.

Run `python reproduce.py` with Python 3.11 and NumPy. No CT, segmentation software or GPU is required. The first comparison subtracts full CT regression error from the pointwise mean-displacement baseline. The second subtracts full CT regression error from abdominal CT regression error.

| Mean position error (mm) | 15 mmHg | 12 mmHg |
| --- | ---: | ---: |
| Mean displacement, full CT | 11.32 | 9.51 |
| Regression, full CT | 7.00 | 5.60 |
| Regression, abdominal CT | 7.35 | 5.86 |

The current `group_results.npz` contains the sample size, sums of the three errors in table order at each pressure and four sorted distributions of paired bootstrap means. Each distribution comprises 2,000 means from resampling individuals with replacement while holding predictions fixed. The script divides each sum by 194, subtracts unrounded means, and computes the 2.5th and 97.5th percentiles using linear interpolation. These summaries support the table and confidence limits. They cannot reproduce individual points in Figure 1, rerun the bootstrap or refit the models.

## Earlier release only

The previously published `position_errors_mm.csv` and `bootstrap_counts.npz` belong to the 2026-12-28 release, commit `34e3ab6`. Only `python reproduce.py --legacy` uses them. The optional `--figure earlier.png` flag in legacy mode plots the earlier data only. Do not combine these two files with the updated model.

[Code license](../LICENSE) · [Attribution and data license](../LICENSE-DATA)
