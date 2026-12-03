"""Load one woven_dataset_v2 cell and get stresses for any in-plane strain."""
import numpy as np, glob
def load_case(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}
def stress_for_strain(c, exx, eyy, gxy):
    s = c["stress"].astype(np.float32)                 # (3, 6, 16, 64, 64)
    return (exx*s[0] + eyy*s[1] + gxy*s[2]) / 1e-3      # (6, 16, 64, 64) MPa
def stress_for_macro_stress(c, sx, sy, txy):
    eps = np.linalg.solve(c["C_GPa"]*1e3, np.array([sx, sy, txy]))
    return stress_for_strain(c, *eps)
if __name__ == "__main__":
    c = load_case(sorted(glob.glob("data/case_*.npz"))[0])
    s = stress_for_macro_stress(c, 100.0, 0.0, 0.0)
    print("C (GPa):\n", c["C_GPa"].round(2)); print("max sx in yarns at 100 MPa:", s[0][c["material"] == 2].max())
