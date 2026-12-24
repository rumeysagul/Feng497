LUG CRACK GROWTH DATASET - T300/914 plain weave, pin-loaded lug
300 lug designs. For each lug: static FE of the lug, first yarn crack, and one fatigue crack growth run of the
woven cell at the critical spot. Units: mm, N, MPa. Strains are absolute (0.002 = 0.2 %), gxy is engineering shear.
This package replaces LugMultiscale_dataset.zip (the first-crack values there used an older definition).

FILES
results.csv               one row per lug (case_id): inputs, first crack, crack growth
growth_curves.csv         crack growth history, one row per crack event
crack_growth.npz          3D crack maps of the 300 growth runs and the woven cell (numpy.load)
fields/case_NNN.csv       one row per lug element within 8 mm of the hole edge, NNN = case_id
MATERIAL_AND_MODEL.txt    material data and simulation rules

results.csv - INPUTS
D_mm, W_over_D, e_over_D  hole diameter, width / D, hole centre to free end / D
n_plies, frac_45, layup   8, 12 or 16 plies of 0.239 mm; share of +-45 plies; fabric angle of each ply, bottom to top
W_mm, e_mm, thickness_mm  same geometry in mm
Fixed: clamped end 6 D from the hole centre, load along +x, rigid frictionless pin without clearance.

results.csv - LUG AND FIRST CRACK
fe_pin_force_N                   pin force at which the FE model and the field files were solved
F_first_crack_N_*                pin force at the first yarn crack
abs_theta_deg_*, r_mm_*          its location: angle from the load direction (sign removed), distance from hole centre
driver_*                         transverse or shear = larger term of the matrix criterion
  suffix static / 1e3 / 1e6      static, or first crack after that many cycles (maximum force, R = 0.1)
crit_ply_angle                   fabric angle of the cracked ply (static)
crit_exx, crit_eyy, crit_gxy     ply strains there at static first crack, 4 x 4 mm average, ply axes
crit_yarn, crit_yarn_sT_MPa, crit_yarn_tL_MPa   cracked yarn, its transverse stress and longitudinal shear
flag_side_lt_4mm, flag_end_lt_4mm   1 = less than 4 mm of material beside / ahead of the hole

results.csv - CRACK GROWTH (woven cell loaded with the strains of the critical spot, R = 0.1)
growth_scale              maximum cyclic strain = growth_scale x (crit_exx, crit_eyy, crit_gxy)
growth_F_max_N            maximum cyclic pin force = growth_scale x F_first_crack_N_static
growth_load_ratio         maximum load / static load that cracks 1 % of the yarn volume
growth_first_crack_logN   log10 cycles at the first crack
growth_logN_X             log10 cycles when X % of the yarn volume is cracked (X = 0.25, 0.5, 1, 1.5, 2)
growth_E_X                stiffness of the cell / undamaged stiffness at that moment
growth_N_end, growth_cracked_end   cycles and cracked yarn fraction at the end of the run
Runs stop at 2 % cracked yarn volume or 1e7 cycles. Empty growth_logN_2 = 1e7 cycles reached first.
crit_* strains are at the static first crack, not at the fatigue load.

growth_curves.csv
case_id, event, N         run, crack event number, cycles
cracked_yarn_fraction     cracked yarn volume / yarn volume after the event
stiffness_ratio           stiffness just before the event / undamaged stiffness
sx_MPa, sy_MPa, txy_MPa   average cell stress just before the event, at maximum load

crack_growth.npz
Grid (z, y, x) = (12, 48, 48), one element per grid cell, 4/48 mm in x and y, 0.2390/12 mm in z. Periodic in x and y.
All runs use the same woven cell, so the cell arrays are given once.
case_id                     (300)               order of the runs in the arrays below
crack_state                 (300, 12, 48, 48)   0 = not cracked, 2 = yarn matrix crack
log10_cycles_to_crack       (300, 12, 48, 48)   log10 cycles at which the element cracked, NaN = not cracked
strain_max                  (300, 3)            exx, eyy, gxy at maximum load
material                    (12, 48, 48)        1 = resin, 2 = yarn
yarn_family                 (12, 48, 48)        0 = resin, 2 = warp (fibres along x), 3 = weft (fibres along y)
fibre_tilt_deg              (12, 48, 48)        out-of-plane fibre angle
element_volume_mm3          (12, 48, 48)
stress_per_unit_strain_MPa  (3, 12, 48, 48, 6)  element stress of the undamaged cell for unit exx, eyy, gxy.
                                                Last axis: SX, SY, SZ, SXY, SYZ, SXZ
Stress of the undamaged cell in run i = sum over k of strain_max[i,k] * stress_per_unit_strain_MPa[k]

fields/case_NNN.csv
ply, ply_angle, x_mm, y_mm, z_mm (x, y from the hole centre), vol_mm3
exx eyy gxy                      strains in ply axes at fe_pin_force_N
sxx syy sxy szz sxz syz          stresses in ply axes at fe_pin_force_N
exx_avg eyy_avg gxy_avg          strains averaged over 4 x 4 mm in the same ply (input to the woven cell)

NUMERICAL ACCURACY (F_first_crack_N_static)
0.5 mm to 0.35 mm lug mesh, 8 designs: within 2.4 %. Double load, 4 designs: within 1.2 %.
Pin mesh five times finer, 5 designs: within 3.6 %.
The first element row at the loaded edge of the hole shows a stripe pattern in the field files. It comes from the
flat facets of the pin mesh and is not a real stress pattern.
