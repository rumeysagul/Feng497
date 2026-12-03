WOVEN_DATASET_V2 - meso-scale stress fields + yarn fatigue first-crack loads, plain-weave carbon/epoxy ply
=========================================================================================================
Ege Mutlu, FENG497 / thesis. Generated 2 Dec 2026: TexGen 3.13 (geometry + smoothed mesh) and ANSYS
Mechanical APDL 2023 R1 (solution). 1,000 unit cells, 0 failed runs.

!! READ FIRST !!
1) Yarn packing (fixed). In the first run 194 of 1,000 cells came out with a yarn fibre fraction above 0.85
   (27 above 0.907, physically impossible): the cells had been screened with an analytic yarn area, but the
   smoothed TexGen mesh gives smaller yarns (mean +0.07 in fibre fraction). Those 194 cells were REPLACED by
   new cells (case numbers 2001+, second Latin hypercube, seed 3031) screened on the yarn volume of the actual
   mesh before solving (4 candidates rejected). Final set: 806 original + 194 replacement = 1,000 cells, all
   with 0.653 <= vf_yarn <= 0.850. Removed cells are listed in excluded.csv (not included in this zip).
2) Fatigue targets. For the x, y and biaxial paths the first crack is ALWAYS transverse tension in a yarn, so
   the fatigue first-crack load is the static one times a near-constant factor (1e3 cycles: 0.837, 1e6: 0.63).
   For shear the factor is 0.83 / 0.54-0.58. With this method the fatigue targets add little information
   beyond the static first-crack load; the per-element stress fields carry the variation.

1. CONTENTS
-----------
data/case_XXXX.npz   one cell each (numpy). Grid arrays are indexed [k, j, i] = [z, y, x], 16 x 64 x 64.
  stress           float16 (3, 6, 16, 64, 64) element stress, MPa, global axes; loads: exx, eyy, gxy = 1e-3
                   (gxy engineering shear); components sx, sy, sz, sxy, syz, sxz.  float16 rounding ~0.05 %.
  material         int8   1 matrix, 2 yarn
  yarn_family      int8   2 warp (along x), 3 weft (along y), 0 matrix
  fibre_tilt_deg   float32 fibre angle above the x-y plane (0.25 deg bins, as used in ANSYS)
  centroid_mm      float32 (16,64,64,3) element centroid (mesh is smoothed, so not a regular grid)
  volume_mm3       float32 element volume
  C_GPa            homogenized in-plane stiffness (rows sx, sy, txy; columns exx, eyy, gxy)
  params           [s, w/s, T, tm, power, vf_yarn, vf_overall]
results.csv          one row per cell (final 1,000): inputs, fibre fractions, Ex, Ey, nuxy, Gxy, C, fatigue/static
                     first-crack loads, failure mode, timings
params.csv           inputs of the final 1,000 cells
pipeline/            scripts and both sampling plans (params_main.csv, params_repl.csv) that regenerate everything (plan.py, worker.py, tg_geom.py, tg2ansys.py,
                     parse_abq.py, fatigue_model.py, fatigue_woven.py) + load_example.py

Any in-plane macro strain:  sigma = (exx*S[0] + eyy*S[1] + gxy*S[2]) / 1e-3   (linear elastic).

2. INPUT PARAMETERS (Latin hypercube, seed 2026)
------------------------------------------------
w_over_s   yarn width / spacing            0.85 - 0.99
T_mm       ply thickness                   0.21 - 0.28 mm
tm_mm      resin layer on each face        0.008 - 0.020 mm   (our assumption)
power      yarn cross-section power        0.4 - 1.0          (TexGen power ellipse; 1 = ellipse)
fixed: yarn spacing s = 2.0 mm (3K, 5 ends/cm, ~200 g/m2 plain weave); derived: yarn height h = (T - 2 tm)/2,
vf_yarn 0.653 - 0.850 (checked on the mesh), vf_overall 0.40 - 0.54.

3. MODEL AND SOURCES
--------------------
Geometry   TexGen (Univ. Nottingham, open source): 4 yarns through the crossover points (+-h/2, cubic
           periodic interpolation), constant power-ellipse section.
Mesh       TexGen octree voxel mesh with Laplacian smoothing (Matveev et al., Composite Structures 254, 2020,
           "Efficient meshing technique for textile composites unit cells of arbitrary complexity"); for this
           thin ply it is a uniform 64 x 64 x 16 grid with smoothed yarn surfaces. 10 smoothing passes
           (default 50 inverted 16 elements; 10 gives none). SOLID185, KEYOPT(2)=3.
           ~20 % of elements give ANSYS shape-quality WARNINGS (mainly warping); run with SHPP,WARN.
           Warp and weft overlap by about one element layer (~0.015 mm) at the crossovers; TexGen assigns
           those elements to one yarn.
Interface  perfectly bonded (shared nodes).
Materials  T300 fibre Ef1 230, Ef2 15, Gf12 15, Gf23 7 GPa, nu 0.2; BSL914C epoxy 4.0 GPa, nu 0.35
           (Soden, Hinton & Kaddour, Compos Sci Technol 58 (1998) 1011 - WWFE). Yarn properties from Chamis
           micromechanics (NASA TM-83320) at the mesh-based yarn fibre fraction (3K T300 = 198 tex,
           1.76 g/cm3, Toray T300 datasheet).
BCs        periodic in x and y (Xia, Zhang & Ellyin, Int J Solids Struct 40 (2003) 1907); top and bottom
           faces kept flat = ply inside a laminate (our choice; nesting ignored). TexGen's smoothing moved
           some face nodes up to 0.026 mm; faces are snapped back to exact periodic copies.
Fatigue    same method as the UD plate dataset: Shokrieh & Lessard normalized fatigue life model
           (J Compos Mater 34 (2000) 1081; constants and corrected transverse form as in J Compos Sci 2 (2018) 9,
           reproduced exactly) + Hashin & Rotem first-crack criterion (J Compos Mater 7 (1973) 448), with
           T300/BSL914C lamina strengths XT 1500, XC 900, YT 27, YC 200, S 80 MPa (WWFE, Soden 1998) and the
           AS4/3501-6 strength-ratio transfer. Load: proportional macro STRESS cycling, R = 0.1, paths x, y,
           equibiaxial, in-plane shear; N = static, 1e3, 1e6.
           Outputs: first_crack_* = worst single yarn element; crack_0.1pct_vol_* / crack_1pct_vol_* = macro
           load at which 0.1 % / 1 % of the yarn volume has reached the criterion (less mesh-sensitive).
           OUR ASSUMPTIONS: yarn = UD lamina with WWFE strengths (lamina Vf 0.60 vs yarn 0.65-0.85);
           3-D -> Hashin-Rotem reduction: sigma_T = transverse principal stress with the larger magnitude,
           tau_L = sqrt(t12^2 + t13^2); resin pockets are NOT checked for fatigue (no neat-epoxy S-N data).

4. VERIFICATION
---------------
a) Fatigue code reproduces the published S-N table (J Compos Sci 2018, Table 1) exactly.
b) Fibre frame: stresses rotated by our post-processing vs ANSYS element-system stresses (RSYS,SOLU):
   max relative difference 1e-4 (rounding) for s11, sigma_T, tau_L.
c) Mesh convergence, case 1, three TexGen meshes:
       grid        elements  Ex GPa  Gxy GPa  x-static first crack (worst elem / 1% vol)  shear (worst / 1% vol)
       48x48x12     27,648   56.80   4.52     103.0 / 114.8 MPa                          23.4 / 31.0
       64x64x16     65,536   56.83   4.47      96.3 / 114.5                              24.3 / 32.8   <- used
       96x96x24    221,184   56.97   4.48      97.3 / 115.6                              23.5 / 32.2
   used vs finest: stiffness < 0.3 %, first-crack loads 1-3 %, 99th-percentile stresses < 2 %;
   single-element peak matrix stress 10 %. (128x128x32 could not be solved on this PC.)
d) Symmetry (final 1,000): Ex = Ey (max diff 0.001 GPa), C12 = C21, C16 = 0, mean through-thickness stress < 0.004 MPa;
   first-crack loads in x and y identical (balanced weave) to 2e-5.
e) Fatigue loads decrease monotonically static > 1e3 > 1e6 in every cell and path.
f) Stiffness vs measurement: Toray 2700 prepreg datasheet, F6273C (T700S-12K plain weave, fibre modulus 230 GPa
   like T300), Vf 48.0-49.4 %: tensile modulus 55.8-58.3 GPa, in-plane shear modulus 4.27-4.55 GPa.
   Model, cells with Vf 0.480-0.494 (n = 152): Ex 59.6-61.8 GPa (median 60.7), Gxy 4.58-5.32 GPa (median 4.91).
   -> model 4-8 % stiffer in tension and 8-17 % in shear. Not like-for-like (12K tow, different resin), but the
   model is clearly on the stiff side: idealized geometry, no voids, perfect bonding.
g) First crack vs measured damage onset: model x-tension static first crack at 0.10-0.21 % strain (worst element,
   median 0.15 %) / 0.14-0.23 % (1 % of yarn volume, median 0.19 %). Measured acoustic-emission damage onset
   in woven carbon/epoxy: 0.2-0.3 % (2x2 twill, warp direction); transverse-yarn damage in plain weave at
   ~0.5 %. -> the predicted first crack is EARLY (conservative) by about 1.5-3x. Likely causes: low lamina YT
   (27 MPa), no in-situ strength increase for constrained yarns, point-wise criterion.
h) Run: 1,000 + 197 replacement cells (194 kept), 4 parallel MAPDL sessions x 2 cores, 0 failures, median per cell: TexGen 4.8 s,
   conversion 3.3 s, ANSYS 50.5 s, post-processing 0.6 s (about 4.1 h in total).

5. LIMITATIONS
--------------
Linear elastic, undamaged; first crack only (no growth); idealized symmetric yarn paths, constant cross-section,
no nesting or voids; WWFE lamina strengths applied to yarns; resin pockets not checked for fatigue; in-plane
loads only; constant amplitude, R = 0.1.
