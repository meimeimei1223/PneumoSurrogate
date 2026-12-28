# Reproduce the reported position errors

The dataset contains one row per held-out individual (194 rows) and six position errors in mm. Each value is the mean distance between the predicted and finite element (FEM) positions at the same anterior abdominal wall points. Smaller values indicate closer agreement with the simulation. These errors quantify agreement with the FEM reference. No intraoperative measurements are included.

| CSV prefix | Prediction applied to the held-out individual |
| --- | --- |
| `baseline` | Mean displacement vector of the other 193 individuals at each corresponding point, using the full CT for alignment and evaluation |
| `full` | Principal component regression using the full CT |
| `abdominal` | The same regression model using an abdominal volume cropped from the full CT |

The suffixes `_15` and `_12` denote pressure in mmHg. All six values in each row belong together. The rows are sorted by the error columns. No case IDs, acquisition dates, personal characteristics, landmark coordinates or displacement fields are provided.

## Run

Use Python 3.11 with NumPy 2.4.4 and Matplotlib 3.10.9. Run from this directory. A GPU, CT images and segmentation software are unnecessary for this step.

```bash
python -m pip install numpy==2.4.4 matplotlib==3.10.9
python reproduce.py --figure figure1.png
```

Omit the figure argument to print the numerical results alone. Choose a new PNG filename for each run. The script gives each individual equal weight and prints the difference of the unrounded errors with paired 95% percentile intervals. The plot uses the 194 pairs of full and abdominal CT errors at 15 mmHg. Points may overlap.

| Mean position error (mm) | 15 mmHg | 12 mmHg |
| --- | ---: | ---: |
| Baseline | 11.32 | 9.51 |
| Regression, full CT | 7.00 | 5.60 |
| Regression, abdominal CT | 7.62 | 6.07 |

## Paired bootstrap

The 2,000 rows of `counts` in `bootstrap_counts.npz` store the original resampling frequencies. Each column corresponds to a CSV row. The order of both individuals and replicates has been changed. Every replicate draws 194 individuals with replacement and keeps the predictions fixed. Multiplying the count matrix by the vector of paired differences and dividing by 194 gives the bootstrap means. Their 2.5th and 97.5th percentiles are the confidence limits. The script checks that the numeric CSV values and their order match the count matrix.

This calculation checks the reported summaries and plot from the saved errors. Repeating the fits would require the individual shape and FEM training data, which are outside this distribution.

[Code license](../LICENSE) · [Data license and attribution](../LICENSE-DATA)
