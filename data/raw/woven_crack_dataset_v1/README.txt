WOVEN COMPOSITE FATIGUE CRACK DATASET  -  data description
===========================================================

Files
  woven_crack_dataset.npz   all arrays (numpy: np.load(...))
  runs.csv                  one row per run (same content as the "runs" entry in the npz)
  MATERIAL_AND_MODEL.txt    material data and the simulation rules that produced the labels

What one run is
  One plain-weave unit cell (T300 fibre / BSL914C epoxy), 4 mm x 4 mm in-plane, thickness T_mm,
  periodic boundary conditions, cyclic uniaxial tension along x, constant amplitude, R = 0.1,
  maximum applied stress Smax_MPa (force / (4 mm x T_mm)).
  Progressive fatigue simulation in ANSYS MAPDL, run until 1 % of the yarn volume is cracked
  (or 1e7 cycles). 190 runs.

Grid
  Every 3D array has shape (190, 12, 48, 48) = (run, z, y, x).
  Run index i matches row i of runs.csv.
  One element per grid cell: 4/48 mm in x and y, T_mm/12 in z. The cell is periodic in x and y.

Arrays in the npz
  runs                   JSON string of the runs.csv table (json.loads(str(z["runs"])))
  material               int8   1 = resin, 2 = yarn
  yarn_family            int8   0 = resin, 2 = warp yarn (fibres along x), 3 = weft yarn (fibres along y)
  fibre_tilt_deg         float32  out-of-plane fibre angle a [deg] in yarn elements (0 in resin).
                                  Fibre direction: warp (cos a, 0, sin a), weft (0, cos a, sin a)
  element_volume_mm3     float32  element volume [mm^3]
  stress_MPa             float32, shape (190, 12, 48, 48, 6): element centroid stress of the
                         UNDAMAGED cell at maximum load Smax_MPa, linear elastic, global x-y-z axes.
                         Last axis order: SX, SY, SZ, SXY, SYZ, SXZ   [MPa]
  crack_state            int8   0 = not cracked by the end of the run,
                                2 = yarn matrix crack (crack plane parallel to the fibres)
  log10_cycles_to_crack  float32  log10 of the cycle number at which the element cracked;
                                  NaN = not cracked. 0 = cracked in the first cycle.

runs.csv columns
  job                    run id
  role                   "train" (150 runs) / "test" (40 runs). Fixed split; the test runs are the ones
                         our own model was evaluated on - use the same split if you want comparable numbers.
  case                   cell geometry id
  w_over_s               yarn width / yarn spacing (yarn spacing = 2.0 mm)
  T_mm                   cell thickness [mm]
  tm_mm                  resin layer thickness on each outer face [mm]
  power                  exponent of the yarn cross-section shape (power ellipse)
  vf_yarn                fibre volume fraction inside the yarns
  Ex_GPa                 in-plane x modulus of the undamaged cell [GPa]
  ratio                  Smax_MPa / static_1pct_load_MPa
  static_1pct_load_MPa   applied stress at which 1 % of the yarn volume would fail in one static load [MPa]
  Smax_MPa               maximum cyclic applied stress [MPa]
  first_crack_logN       log10 cycles at the first cracked element
  logN_025, logN_05, logN_1   log10 cycles when 0.25 %, 0.5 %, 1 % of the yarn volume is cracked
  E_025, E_05, E_1       x stiffness of the cell / undamaged x stiffness at those same moments

Notes
  - Cracked volume % = sum of element_volume_mm3 of cracked elements / total yarn volume of that run.
  - Job 183 reached 1e7 cycles before 1 % cracked: logN_1 and E_1 are empty for that run.
  - All 190 runs use the same mesh density, material system and loading direction.
