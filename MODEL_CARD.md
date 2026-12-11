# Model card: PneumoSurrogate 1.0.0

- **What it predicts:** the displacement computed by a fixed finite-element model of pneumoperitoneum (skin, abdominal-cavity wall, underside of the diaphragm; 7-15 mmHg).
  It reproduces that FE model; it does not predict measured insufflation.
- **Inputs:** a pre-insufflation CT and its TotalSegmentator 2.18 labels.
- **Model:** shape principal components of grid points placed between the iliac crests and the xiphoid tip, ridge regression to the principal components of the FE displacement
  (80 shape components, ridge penalty 10); visible-point posterior scores when part of the body is outside the CT.
- **Training data:** 145 CTs of a public dataset (FDG-PET-CT-Lesions, The Cancer Imaging Archive) and their FE results. Case identifiers are not included.
- **Evaluation:** leave-one-out on the training cases (README, Accuracy). No external CT has FE results; external CTs are counted only (how many pass, stop, carry cautions).
- **Limits:** the FE model is a fixed construction (one set of material parameters); the surrogate inherits its assumptions. Not validated against measured insufflation.
  Not for clinical decisions.
- **License:** code MIT; fitted model and derived data: LICENSE-DATA.
- **Contact / authors:** Meidai Kasai.
