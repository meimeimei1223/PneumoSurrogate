# PneumoSurrogate194

Predict surface displacements at 12 and 15 mmHg from a single preinsufflation CT. This research model approximates finite element simulations. Its errors against actual intraoperative motion are unknown. It has no validated clinical use.

This directory is self-contained. The 194-person model uses ten landmarks for both rotation and translation and regresses three displacement components on 23 shape scores. The earlier v1.0.0 model used 145 individuals and a different pressure range and regression method. Keep each version's files together.

## December 30, 2026 update (L5 boundary first)

Use the new code and fitted parameters together. Previous output directories cannot be reused across versions. The model was refitted on all 194 full scans. The input and output coordinates remain RAS+ in mm.

The inferior diaphragmatic surface is estimated from the abdominal cavity boundary near thoracic structures. Only pericardium voxels inside the axis-aligned bounding box of the segmented heart contribute. If no heart is segmented, pericardium voxels are ignored. The heart, mediastinum and other thoracic labels remain separate inputs to the boundary test.

The code locates the sacrum–L5 boundary first on every scan. In a central region of each axial slice, it looks for the first slice where L5 outnumbers S1 and sacrum combined after a slice with the reverse pattern, moving cranially. Above this boundary, continuous intervals of vertebral bone define centers for the alignment curve. Adjacent vertebrae can share one interval. Inspect the landmarks before using a result. The status field `l5_boundary` records the method (`ts_first`).

## Verify the paper

To verify Table 1 and the paired confidence intervals, see [Evaluation](evaluation/README.md). The current analysis uses group summaries. The individual errors and resampling counts previously published in that folder apply only to the earlier version.

## Test with no CT

Use Python 3.11 on Linux. From this directory, run the following commands in a fresh environment.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.4.4 scipy==1.17.1
python example.py
```

The example uses the fitted mean shape. Each pressure should give 8,520 points. The first displacement in mm should be approximately (0.0609, 4.5171, −2.5369) at 12 mmHg and (0.0636, 4.9928, −3.1093) at 15 mmHg. These are software checks. They do not estimate prediction error.

## Set up CT segmentation

The reference environment used Ubuntu 22.04, Python 3.11 and a CUDA GPU with 12 GB of memory. See [versions.txt](versions.txt). A compatible NVIDIA driver and the following separate downloads are required. Review the terms for [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) and its model weights before downloading. Use a private local workspace.

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip check
export TOTALSEG_HOME_DIR="$HOME/.totalsegmentator_pneumo194"
unset TOTALSEG_WEIGHTS_PATH
python -c "from totalsegmentator.config import setup_totalseg, set_config_key; setup_totalseg(); set_config_key('send_usage_stats', False)"
for task in total total_fast body body_fast trunk_cavities pleural_pericard_effusion
do
    totalseg_download_weights -t "$task" || break
done
python -B check_install.py
```

Keep the same environment and `TOTALSEG_HOME_DIR` when running the model. The default path is `~/.totalsegmentator`. The six download groups supply eleven weight directories, numbered 291–295, 297–300, 315 and 343. The inference workflow uses four segmentation tasks. The kit checks local model files, the software version, the GPU and the usage reporting setting. Hardware and library differences can change segmentations.

## Predict from one CT

Supply one deidentified three-dimensional NIfTI CT in Hounsfield units with physical units in mm, a valid axis-aligned affine and consistent coded transforms. Include the complete abdominal contour, both iliac crests, the xiphoid tip and enough vertebral bodies to define the centerline. For evaluation, each abdominal volume was cropped from the full scan. The lower limit was the superior margin of the pubic symphysis. The upper limit was the more cranial of two levels, 60 mm above the xiphoid tip and 20 mm above the uppermost point of the largest connected liver component. The segmented liver was used only to set the experimental crop. Pass an external CT as acquired. The program does not recrop it to these limits. Accuracy on independently acquired scans remains untested.

```bash
python -B run.py --ct /path/to/preinsufflation.nii.gz --out /path/to/new-private-directory
```

Use a new output directory. Supply `--assume-mm` only when the header units are unknown and you independently verified the image scale. Leave Python assertions enabled. The output contains a working CT copy, labels, logs and preview images. Keep the entire output directory private.

1. Check that `status.json` reports `ok`. An error means the prediction is unavailable.
2. Review `preview.png` and the segmentations on the CT. Check each hip bone on its most cranial labeled slice and adjacent slices. The point is the centroid of that slice's label. Check the xiphoid tip in the sagittal plane, the vertebral centerline, and the skin and cavity boundaries. Withhold the result if these do not match the anatomy.
3. Read the points from `prediction.npz`. All point coordinates and vectors use the input CT physical RAS+ axes in mm. The ten rows of `pose` contain the left and right iliac crest landmarks, the xiphoid tip and seven centerline points.

```python
import numpy as np

with np.load("/path/to/new-private-directory/prediction.npz", allow_pickle=False) as p:
    before = p["xyz"]
    after_12 = before + p["displacement_12_mm"]
    after_15 = before + p["displacement_15_mm"]
    skin = p["grid"][:, 0] == 2
    interpolated = p["source"] == 2
```

The first grid column labels the inner abdominal wall (0), inferior diaphragm (1) or skin (2). The other columns index grid locations. A directly predicted point has source 1. Source 2 copies the nearest directly predicted displacement on the observed inferior diaphragm, using preinsufflation distance in mm. See `nearest_distance_mm` and the diaphragm counts in `status.json`. This step applies only to inference. It did not enter the anterior wall evaluation. A missing point has no displacement estimate. The output is a set of surface points.

## Segmentation options

The default runs the four TotalSegmentator tasks in one child process. The whole-body, body and trunk-cavity tasks can share the 1.5 mm input image. Each network still uses its own normalization and weights. The effusion task retains its own crop. The software uses the sequential prediction interface in nnU-Net 2.7.0. Add `--standard` to run the previous separate-process implementation. Both segmentation modes use the same landmark, regression and output code.

For another run on the identical CT, add `--reuse /path/to/prior-output`. Use only trusted private outputs generated by the same version in default mode. The program checks the prepared CT, model files, software identifiers and mask checksums. It recomputes missing tasks and rejects mismatches. To reuse only specific tasks, add e.g. `--reuse-tasks total body trunk_cavities`. Output from `--standard` or an earlier version is incompatible. The program always recomputes landmarks and displacements.

See `work/segments.json` for computed and reused masks, and `work/worker.json` for network counts and input reuse when segmentation runs. These files are private. Neither a matching checksum nor agreement between implementations establishes clinical accuracy.

## Scope and attribution

The distributed model was fitted to all 194 individuals. The study estimated error using 194 separate models, each trained on 193 individuals. For the updated model, we provide aggregate error sums and paired bootstrap means. The package does not include the scans, per-person surface coordinates, FEM fields or segmentation weights needed to repeat the full analysis.

Cite Meidai Kasai, *PneumoSurrogate194*, model version `20261230-l5-rigid10-pcr-xyz`, and the following sources.

- Gatidis S, Kuestner T (2022). A whole-body FDG-PET/CT dataset with manually annotated tumor lesions (FDG-PET-CT-Lesions) (Version 2) [dataset]. The Cancer Imaging Archive. [Defaced CT images](https://www.cancerimagingarchive.net/collection/fdg-pet-ct-lesions/), [DOI](https://doi.org/10.7937/gkr0-xv29).
- Wasserthal J et al. TotalSegmentator. Radiol Artif Intell. 2023. [DOI](https://doi.org/10.1148/ryai.230024).

[MIT license for code](LICENSE) · [CC BY 4.0 for fitted parameters and evaluation data](LICENSE-DATA). See [lib/origin.json](lib/origin.json) for provenance and [files.sha256.json](files.sha256.json) for file checksums. Use binary-preserving checkout or extraction to keep the checksums intact.
