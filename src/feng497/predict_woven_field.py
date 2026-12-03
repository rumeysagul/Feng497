"""Dört girdiden örgü hücresinin eleman bazında gerilme alanını tahmin et.

Örnek (100 MPa x çekmesi):
    python -m feng497 predict-woven-field --w-over-s 0.92 --T 0.24 --tm 0.014 --power 0.75 \\
        --sigma-x 100 --output alan.npz --png alan.png
"""

import argparse
import hashlib
import io
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .woven import INPUT_COLUMNS, make_features
from .woven_field import (
    COMPONENTS, FIELD_METADATA_FILE, FIELD_MODEL_FILE, GRID, MATRIX, first_crack_loads,
    predict_fields, stress_for_macro_load, yarn_measures,
)


def load_field_model():
    if not FIELD_MODEL_FILE.is_file() or not FIELD_METADATA_FILE.is_file():
        raise ValueError("Gerilme alanı modeli bulunamadı. Önce train-woven-field --data-dir <paket> çalıştırın.")
    meta = json.loads(FIELD_METADATA_FILE.read_text(encoding="utf-8"))
    stored = FIELD_MODEL_FILE.read_bytes()
    if hashlib.sha256(stored).hexdigest() != meta.get("model_sha256"):
        raise ValueError("Gerilme alanı modeli kayıtlı hash ile eşleşmiyor.")
    bundle = joblib.load(io.BytesIO(stored))
    if bundle["girdiler_sirayla"] != list(INPUT_COLUMNS):
        raise ValueError("Model girdi sırası eşleşmiyor.")
    return bundle


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="feng497 predict-woven-field", description=__doc__.splitlines()[0])
    parser.add_argument("--w-over-s", type=float, required=True, help="iplik genişliği / aralık (0.85–0.99)")
    parser.add_argument("--T", type=float, required=True, help="katman kalınlığı [mm] (0.21–0.28)")
    parser.add_argument("--tm", type=float, required=True, help="yüzey reçine kalınlığı [mm] (0.008–0.020)")
    parser.add_argument("--power", type=float, required=True, help="iplik kesit şekli (0.4–1.0)")
    parser.add_argument("--sigma-x", type=float, default=100.0, help="makro sigma_x [MPa], varsayılan 100")
    parser.add_argument("--sigma-y", type=float, default=0.0, help="makro sigma_y [MPa]")
    parser.add_argument("--tau-xy", type=float, default=0.0, help="makro tau_xy [MPa]")
    parser.add_argument("--output", help="alanları .npz olarak kaydet")
    parser.add_argument("--png", help="orta kalınlık kesitinin resmini kaydet")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cell = pd.DataFrame([{"w_over_s": args.w_over_s, "T_mm": args.T, "tm_mm": args.tm, "power": args.power}])
    bundle = load_field_model()
    fields = predict_fields(bundle, make_features(cell))
    unit, local, family, tilt = fields["stress"][0], fields["local"][0], fields["family"][0], fields["tilt"][0]
    stiffness = fields["C_GPa"][0]
    stress = stress_for_macro_load(unit, stiffness, args.sigma_x, args.sigma_y, args.tau_xy)
    local_stress = stress_for_macro_load(local, stiffness, args.sigma_x, args.sigma_y, args.tau_xy)
    yarn = family != MATRIX
    s11, sigma_t, tau_l = yarn_measures(local_stress[:, yarn])

    print(f"Makro yük: sigma_x = {args.sigma_x:g}, sigma_y = {args.sigma_y:g}, tau_xy = {args.tau_xy:g} MPa")
    print(f"Tahmin edilen rijitlik: C11 = {stiffness[0, 0]:.2f}, C12 = {stiffness[0, 1]:.3f}, "
          f"C66 = {stiffness[2, 2]:.3f} GPa")
    print(f"İplik hacim oranı (eleman sayısıyla): {yarn.mean():.3f}")
    print("\nEleman gerilmeleri [MPa] (en büyük mutlak değer / 99. yüzdelik):")
    for k, component in enumerate(COMPONENTS):
        values = np.abs(stress[k])
        print(f"  {component:4s} {values.max():8.2f} / {np.percentile(values, 99):8.2f}")
    print(f"\nİpliklerde fiber yönü s11: {np.abs(s11).max():.2f}, enine sigma_T: {sigma_t.max():.2f}, "
          f"boyuna kayma tau_L: {tau_l.max():.2f} MPa")
    cracks = first_crack_loads(local, family, fields["volume"][0], stiffness, bundle["fatigue_strengths"])
    print("\nAlandan hesaplanan ilk çatlak tepe yükü [MPa], iplik hacminin %1'i (R = 0.1):")
    for path in ("x", "biax", "shear"):
        values = [cracks[f"crack_1pct_vol_{path}_{level}_MPa"] for level in ("static", "1e3", "1e6")]
        print(f"  {path:5s} statik {values[0]:7.2f}   10³ {values[1]:7.2f}   10⁶ {values[2]:7.2f}")
    print("Not: Çatlak yükleri için predict-woven (skaler model) daha doğrudur; bu komutun amacı alanı görmek.")

    if args.output:
        np.savez_compressed(args.output, stress_MPa=stress.astype(np.float32), unit_stress=unit,
                            yarn_axis_stress_MPa=local_stress.astype(np.float32),
                            yarn_family=family, fibre_tilt_deg=tilt, volume_mm3=fields["volume"][0],
                            C_GPa=stiffness, components=np.array(COMPONENTS))
        print(f"\nAlanlar kaydedildi: {args.output}  (stress_MPa: 6 x {GRID[0]} x {GRID[1]} x {GRID[2]})")
    if args.png:
        z = GRID[0] // 2
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
        for ax, name in zip(axes, ("sx", "sy", "sxy")):
            data = stress[COMPONENTS.index(name), z]
            limit = max(np.abs(data).max(), 1e-9)
            image = ax.imshow(data, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit, extent=(0, 2, 0, 2))
            ax.contour(np.linspace(0, 2, 64), np.linspace(0, 2, 64), yarn[z], levels=[0.5], colors="k",
                       linewidths=0.4)
            ax.set(title=f"{name} [MPa], orta kalınlık", xlabel="x [mm]", ylabel="y [mm]")
            fig.colorbar(image, ax=ax, shrink=0.85)
        fig.tight_layout()
        fig.savefig(args.png, dpi=140)
        plt.close(fig)
        print(f"Resim kaydedildi: {args.png}")


if __name__ == "__main__":
    main()
