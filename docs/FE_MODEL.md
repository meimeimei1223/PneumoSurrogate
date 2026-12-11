# Finite-element model of pneumoperitoneum used for the training displacements

This document describes the finite-element (FE) model that produced the abdominal-wall displacements on which PneumoSurrogate 1.0.0 was trained and evaluated. The FE pipeline is not part of the released code; this document is its description. The model is one fixed design: the tissue labels, mesh rules, material constants, boundary conditions and the baseline-pressure formula were set once and applied in the same way to every case. The FE displacements have not been compared with measured pneumoperitoneum in the same patients. They are a reproducible reference for the surrogate, not a validated prediction of real abdominal-wall motion. Changing the coefficients, the Poisson's ratio, the mesh, the boundary conditions or the baseline-pressure formula changes the displacements.

## 1. Tissue labels and mesh

The input is the pre-insufflation CT and its TotalSegmentator 2.18.0 labels (Wasserthal et al., 2023). Each trunk voxel receives the first matching label in this order: bone, costal cartilage, muscle, a tube made of the great vessels and the oesophagus, the whole heart within the pericardium, mediastinum, left and right pleural cavities, and abdominal cavity. Trunk voxels that match none of these are soft tissue.

The label image is mapped onto a regular grid with edge length h = 10.5 mm, and each cell takes its most frequent label. The following rules are then applied once each, in this order: grid, left–right separation, closing of cavities, diaphragm, connected components, rib connection, costovertebral, sternocostal and sternoclavicular joints, and tetrahedralisation. Each cell is split into 6 tetrahedra. Aponeuroses, peritoneum and diaphragmatic crura have no labels and are not modelled.

The model extends from a plane 10 mm above the most cranial point of T1, the first ribs and the lung apices, down to the higher of a plane 75 mm below the lower ischial tuberosity and the lowest image slice.

| Mesh size over all cases | Median | Range |
|---|---|---|
| Nodes | 35,341 | 22,239–56,596 |
| Tetrahedra | 155,844 | 91,272–264,042 |

## 2. Materials

The strain energy of the first-order Ogden law is W = (c/m²) Σᵢ (λ̃ᵢ^m − 1) + (κ/2)(ln J)², where λ̃ᵢ are the deviatoric principal stretches, J is the volume ratio and κ the bulk modulus. The small-strain shear modulus is c/2.

| Part | Law | Values | Source |
|---|---|---|---|
| Bone | neo-Hookean | E 5 GPa, ν 0.3; rib cells E 0.1 GPa | — |
| Costal cartilage, costovertebral and sternoclavicular joints | neo-Hookean | E 0.1 MPa, ν 0.3; not changed in calibration | — |
| Muscle, soft tissue, mediastinum, tube | first-order Ogden, m = 17 | c_w = 4 kPa, chosen by calibration; starting value 7 kPa | Remus et al., 2024 |
| Heart | first-order Ogden | c = 2 × in-vivo MR-elastography stiffness | Wang et al., 2026 |
| Diaphragm | first-order Ogden | c = f_dia × 2 × in-vivo shear modulus × thickness ÷ h, f_dia = 0.0625 | Zhang et al., 2024 |
| Volumetric term, all deformable parts | (κ/2)(ln J)² | small-strain Poisson's ratio 0.45; this value is not taken from the literature | — |
| Pleural cavities | p = ΔV / C | C = 94 mL/cmH₂O, divided between the left and right cavities by volume | Nakazawa et al., 2022 |

Muscle, soft tissue, mediastinum and tube share the single coefficient c_w; no separate fascial or membrane layers are modelled.

## 3. Boundary conditions

Nodes are fixed on the upper and lower cut planes, on the boundary between trunk and limbs, in the cells of the vertebrae, sacrum and hip bones, at the perineum, and on the dorsal surface in contact with the table. The pleural cavities follow the pressure–volume relation in the table above.

## 4. Baseline pressure and initial stress

The intra-abdominal pressure before insufflation, P_b, is set per case from the sagittal abdominal diameter, SAD:

P_b = 2 + 0.043 × (SAD − 213.2) mmHg, and 0 if negative.

SAD is the anteroposterior distance of the trunk label without the arms, from the back in contact with the table to the highest point of the abdomen, on the slice midway between the lower end of L4 and the upper end of L5. The intercept is the reported mean pressure at the start of CO₂ insufflation, 2 mmHg with SD 1 mmHg (Yıldırım et al., 2024). The slope is 0.043 ≈ 0.7356 × (17 − 10) ÷ (10 × (32 − 20)) mmHg/mm: the difference in mean bladder pressure, in cmH₂O, divided by the difference in mean SAD, in cm, of 15 patients before and one year after weight-loss surgery (Sugerman et al., 1998), where 0.7356 converts cmH₂O to mmHg and 10 converts cm to mm. The association between SAD and bladder pressure is also reported in (Sugerman et al., 1997). This slope is a difference between group means used as a within-person relation. The reference SAD, 213.2 mm, is the mean SAD of the 6 calibration cases.

The tissue is taken to be stress-free at zero abdominal pressure. Keeping the CT geometry, the initial stress up to P_b is stored element by element; the stored state is iterated until the largest displacement solved at P_b is below 0.1 mm, for at most 20 iterations. Cases in which this tolerance is not reached are kept. The initial stress of the diaphragm alone is then reset to zero, and the equilibrium at P_b is the pre-insufflation state.

## 5. Loading and solution

A uniform follower pressure is applied to the surface of the abdominal cavity, from P_b up to 15 mmHg, in equal steps of at most 1 mmHg up to 12 mmHg, followed by steps at 13, 14 and 15 mmHg. Static equilibrium is solved with Newton's method in SOFA 22.12.00 (Faure et al., 2012). A step has converged when the force residual is at most 10⁻⁶ times the nodal force of 1 mmHg of abdominal pressure. A step that does not converge within 25 Newton iterations is solved again with half the pressure increment, up to 4 times; if it still does not converge, the case stops at that step. Running the same input twice gives the same output; this was checked with 2 runs.

## 6. Calibration of c_w and f_dia

The two coefficients were chosen by solving 6 calibration cases at each step of a grid, without looking at the error of the surrogate. The calibration cases were taken from the first 20 training cases to resemble the cohort of the reference measurement: all women aged 50–75 years, and 1 man of the same age whose waist circumference and spine length were closest to the medians of the 20 cases. The grid was c_w = 2, 3, 4, 5, 7 kPa and f_dia = 0.0625, 0.125, 0.25, 0.5, 1.

c_w was compared with the elevation of the anterior abdominal wall at 15 mmHg measured in 65 patients (Gritter et al., 2025), for the whole region and for its medial and lateral zones. The global mean and SD are from the text of that paper; the medial and lateral values are those printed in its figure. The literature quantity is the Euclidean distance of skin markers before and after insufflation; the model quantity is the mean magnitude of skin-node displacement from the pre-insufflation state over each zone, with the zones defined by the landmark rules of the released code. For each step, D is the sum over the three zones of the squared difference between the calibration-case mean and the literature mean divided by the literature SD. The step with the smallest D is chosen; when two steps differ in D by less than 0.005, the step with the larger c_w is chosen. The step c_w = 2 kPa was not a candidate because a calibration case did not converge at all load steps.

| c_w, kPa | Global, mm | Medial, mm | Lateral, mm |
|---|---|---|---|
| 3 | 37.2, SE 4.1 | 50.6, SE 5.6 | 22.0, SE 2.7 |
| 4, chosen | 32.2, SE 3.3 | 44.0, SE 4.6 | 18.8, SE 2.1 |
| 5 | 29.3, SE 2.9 | 40.2, SE 4.1 | 17.0, SE 1.8 |
| 7 | 25.8, SE 2.5 | 35.7, SE 3.6 | 14.7, SE 1.5 |
| Literature mean ± SD | 3.6 ± 0.9 cm | 4.3 ± 1.3 cm | 2.5 ± 1.3 cm |

D was 0.4092 at 3 kPa and 0.4138 at 4 kPa. The difference, 0.0045, is below 0.005, so c_w = 4 kPa was chosen. The differences between steps are of the same size as the standard errors of the calibration means, so the coefficients are not uniquely determined; the surrogate was also evaluated with teachers made with c_w = 3 and 5 kPa.

f_dia was chosen as the step whose calibration-case mean decrease in the distance between the diaphragm dome and the lung apex at 12 mmHg was closest to the literature mean, 1.9 cm (Andersson et al., 2005).

| f_dia | Decrease at 12 mmHg, calibration-case mean, mm |
|---|---|
| 0.0625, chosen | 20.3 |
| 0.125 | 16.0 |
| 0.25 | 12.8 |
| 0.5 | 10.9 |
| 1 | 9.3 |
| Literature mean | 1.9 cm |

The target lies between the values of the two lowest steps.

## 7. Quantity used as the teacher

The teacher is the displacement from the CT geometry, so it includes the displacement up to P_b. With the P_b step placed first, the displacement at each of the 9 integer pressures from 7 to 15 mmHg is taken at the same step or by linear interpolation between the two nearest steps; 7 mmHg is missing when P_b is above 7 mmHg, because there is no lower step. The FE surface displacement is linearly interpolated to the surrogate's grid points where the same row and ray of the grid meet the FE surface: the outer surface of the mesh for skin points, and the pressurised surface for the abdominal-wall and diaphragm points.

## 8. Sensitivity of the teacher to the design

On the 6 calibration cases, a mesh edge length of 8 mm made the mean displacement of the anterior abdominal region at 15 mmHg 1.106 times larger on average, and a Poisson's ratio of 0.49 made it 0.722 times. Gravity, abdominal organs as separate bodies, table tilt, the depth of muscle relaxation, adhesions and previous surgery are not modelled.

## References

- Andersson LE, et al. (2005). *Anesthesiology* 102(2):293–299. https://doi.org/10.1097/00000542-200502000-00009
- Faure F, et al. (2012). *Studies in Mechanobiology, Tissue Engineering and Biomaterials* 283–321. https://doi.org/10.1007/8415_2012_125
- Gritter ST, et al. (2025). *Journal of Robotic Surgery* 19(1):607. https://doi.org/10.1007/s11701-025-02757-9
- Nakazawa K, et al. (2022). *JA Clinical Reports* 8(1):10. https://doi.org/10.1186/s40981-022-00501-y
- Remus R, et al. (2024). *Frontiers in Bioengineering and Biotechnology* 12:1384062. https://doi.org/10.3389/fbioe.2024.1384062
- Sugerman H, et al. (1997). *Journal of Internal Medicine* 241(1):71–79. https://doi.org/10.1046/j.1365-2796.1997.89104000.x
- Sugerman H, et al. (1998). *International Journal of Obesity* 22(3):230–235. https://doi.org/10.1038/sj.ijo.0800574
- Wang J, et al. (2026). *Radiology Advances* 3(4):umag032. https://doi.org/10.1093/radadv/umag032
- Wasserthal J, et al. (2023). *Radiology: Artificial Intelligence* 5(5):e230024. https://doi.org/10.1148/ryai.230024
- Yıldırım E, et al. (2024). *Reports* 7(3):52. https://doi.org/10.3390/reports7030052
- Zhang T, et al. (2024). *International Journal of General Medicine* 17:4015–4024. https://doi.org/10.2147/ijgm.s478136
