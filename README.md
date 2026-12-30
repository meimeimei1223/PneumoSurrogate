# PneumoSurrogate

## 194-person study | 10-landmark alignment

[Inference code and fitted model](PneumoSurrogate194/README.md) · [Verify Table 1 and paired confidence intervals](PneumoSurrogate194/evaluation/README.md)

For this study, use the files inside the **PneumoSurrogate194** directory. The input is one preinsufflation CT. The model predicts displacements at 12 and 15 mmHg relative to a finite element simulation. Inference uses a model fitted to all 194 individuals. The updated evaluation uses group summaries from leave-one-out models fitted to 193 individuals per fold. Use the code and weights for `20261230-l5-rigid10-pcr-xyz` together. The 2026-12-28 evaluation inputs refer to the prior model.

The package metadata, installation commands and archived releases for v1.0.0 below refer to the earlier 145-person study. The two models have different pressure ranges, alignment and regression methods. The earlier DOI identifies only that release.

## Earlier 145-person study | v1.0.0

PneumoSurrogate reproduces, from a pre-insufflation CT, the displacement that a **fixed finite-element (FE) model of pneumoperitoneum** computes for the skin, the
abdominal-cavity wall and the underside of the diaphragm at 7-15 mmHg. It is a statistical surrogate of that FE model: it predicts what the FE model would give,
**not** the displacement measured during an actual insufflation. Research use only; not a medical device.

Version 1.0.0. Code: MIT (LICENSE). Fitted model and derived data: see LICENSE-DATA.

## What it needs
- A CT in NIfTI format covering the abdomen (whole-body or abdomen-only).
- The TotalSegmentator 2.18 multilabel outputs of that CT: `total`, `body` and `trunk_cavities` are required; `pleural_pericard_effusion`, `abdominal_muscles` and
  `lung_nodules` are read by the cautions when present. TotalSegmentator is not part of this package. The labels used to fit the model were made with:

```
pip install TotalSegmentator==2.18.0
TotalSegmentator -i ct.nii.gz -o labels/total.nii.gz --ml -ta total
TotalSegmentator -i ct.nii.gz -o labels/body.nii.gz --ml -ta body
TotalSegmentator -i ct.nii.gz -o labels/trunk_cavities.nii.gz --ml -ta trunk_cavities
TotalSegmentator -i ct.nii.gz -o labels/pleural_pericard_effusion.nii.gz --ml -ta pleural_pericard_effusion
TotalSegmentator -i ct.nii.gz -o labels/abdominal_muscles.nii.gz --ml -ta abdominal_muscles --force_split
TotalSegmentator -i ct.nii.gz -o labels/lung_nodules.nii.gz --ml -ta lung_nodules      # whole-body CTs: read by criterion 1.4
```

## Usable CTs
- Axial CT whose axes are aligned with the patient axes: after reorientation to RAS the affine must be diagonal (otherwise the program stops with an error).
- At least one reference visible in the CT: both iliac crests, or the xiphoid tip (with only one, see `caution_one_reference` below).
- The sacrum and at least 2 vertebral bodies above it in the labels (spine line), and skin points on the grid.
- At least 10 % of the model's grid points inside the CT.
- The model was fitted on the CTs of whole-body FDG-PET/CT examinations of a public dataset (MODEL_CARD.md). For CTs unlike these, the prediction is outside the
  training data; the CT checks of the study (cautions, below) are reported with every prediction.

## Install and run
```
pip install .
pneumo-predict --ct ct.nii.gz --labels labels/ -o out/            # whole-body CT
pneumo-predict --ct ct.nii.gz --labels labels/ -o out/ --abdomen-only
```
Python: `pneumosurrogate.predict.predict(ct, labels_dir, out, kind="whole_body" | "abdomen_only")`.

## Outputs
- `out/P5_L2/prediction.npz`: `grid` (integer key of each grid point; first column = surface: 0 = abdominal-cavity wall, 1 = underside of the diaphragm, 2 = skin),
  `xyz` (point positions in NIfTI world coordinates, RAS, mm), `pred` (displacement in mm, array pressures x points x 3, same axes) and `pressures` (7-15 mmHg).
- `out/summary.json`: state (`predicted` or `stopped`), where and why it stopped, the scale used (`G2`: both references; `G2c` / `G2x`: one reference only),
  `caution_one_reference`, the fraction of visible model points, and the cautions.

## How it works
1. Landmarks from the labels: the tops of both iliac crests, the tip of the xiphoid process, and a spine centre line through the vertebral-body centres above the sacrum.
2. Surfaces made from the labels only (filled, largest component, Gaussian smoothing, marching cubes): skin = surface of the trunk label without the parts next to the
   extremities; abdominal-cavity wall = surface of the abdominal-cavity label; underside of the diaphragm = the part of that surface facing the chest.
3. A grid on these surfaces, placed along the spine line and scaled between the iliac-crest height and the xiphoid tip.
4. Pose to a template, shape principal components of the visible grid points, and a ridge regression to the principal components of the FE displacement
   (80 shape components; fitted on 145 training cases).

## When it stops, and cautions
It stops (no prediction) when: a required label file (`total`, `body`, `trunk_cavities`) is missing; the spine line cannot be made (no sacrum, fewer than 2 vertebral bodies
above it); neither reference (both iliac crests, xiphoid tip) is visible in the CT; the surfaces cannot be made; the grid has no skin points; fewer than 3 pose points are
available; or fewer than 10 % of the model's grid points are visible in the CT.
With one reference only, the other end of the grid is placed at the training median length (171.7 mm) and `caution_one_reference` is set.
The CT checks of the study (criteria 1.1, 1.2, 1.4) are recorded as cautions and never stop the prediction.

## Accuracy (leave-one-out on the training cases; quantity: mean displacement magnitude of the anterior abdominal skin in the evaluation region)
| Pressure | Mean absolute error (95 % CI), mm | Mean-displacement baseline, mm | Difference to baseline (95 % CI), mm | Error converted to pressure, median (90th percentile), mmHg |
|---|---|---|---|---|
| 10 mmHg | 2.61 (2.29-2.95) | 5.60 | -2.99 (-3.66 to -2.31) | 1.00 (2.85) |
| 12 mmHg | 3.14 (2.76-3.55) | 6.16 | -3.02 (-3.73 to -2.29) | 1.24 (3.30) |
| 15 mmHg | 4.22 (3.68-4.78) | 7.41 | -3.20 (-4.08 to -2.32) | 1.71 (4.08) |

## Citation
See CITATION.cff. Release 1.0.0 is archived on Zenodo: https://doi.org/10.5281/zenodo.25095677 (all versions: https://doi.org/10.5281/zenodo.25095676).
