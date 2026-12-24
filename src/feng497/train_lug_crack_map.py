"""Lug 3B çatlak haritası modeli: %2 iplik hacmi çatladığında hangi elemanlar çatlar?

Kullanım:
    python -m feng497 train-lug-crack-map --data-dir <crack_growth.npz klasörü veya dosya yolu>

Tüm 300 koşu aynı plain-weave birim hücresini (12 x 48 x 48, t = 0.239 mm) kullanır.
Hasarsız gerilme:
    stress_i = sum_k strain_max[i, k] * stress_per_unit_strain_MPa[k]

Fizik kontrolü:
    Hasarsız gerilmeden S–N + Hashin–Rotem + 0.125 mm ortalama kuralıyla hesaplanan
    en erken çatlama ömrü, results.csv içindeki growth_first_crack_logN ile karşılaştırılır.

Model:
    HistGradientBoostingClassifier, iplik elemanının %2 çatlak boyutunda çatlamış olma
    olasılığını öğrenir. Karşılaştırma (fizik baseline'ı): redistribution olmadan en kısa
    initiation ömrüne göre %2 hacim seçimi.
"""

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from .crack import GRID, RESIN, WARP, WEFT, initiation_life
from .lug import (
    DATASET_VERSION,
    MODELS_DIR,
    PLY_THICKNESS_MM,
    REPORTS_DIR,
    RESULTS_FILE,
    SPLIT_FILE,
    load_npz,
    load_split,
    regime_mask,
)
from .train_crack_map import iou, select_top, tolerant_iou

MAP_MODEL_FILE = MODELS_DIR / "lug_crack_map_hgb.joblib"
MAP_METADATA_FILE = MODELS_DIR / "crack_map_model_info.json"
TARGET_FRACTION = 0.02  # %2 iplik hacmi
CV_SPLITS = 5

LUG_ELEMENT_FEATURES = (
    "life_minus_run_min",
    "life_rank_pct",
    "sigma_T",
    "tau_L",
    "neighbour_min_life",
    "neighbour_mean_life",
    "neighbour_low_life_share",
    "z_position",
    "yarn_family",
    "fibre_tilt_deg",
    "distance_to_resin",
    "sin_x_phase",
    "cos_x_phase",
    "sin_y_phase",
    "cos_y_phase",
    "is_shear",
    "growth_load_ratio",
    "exx_max",
    "eyy_max",
    "gxy_max",
)


def make_classifier():
    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.06,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        random_state=0,
    )


def static_geometry_arrays(data):
    family = data["yarn_family"]
    tilt_deg = data["fibre_tilt_deg"]
    volume = data["element_volume_mm3"]
    yarn = family != RESIN
    distance = ndimage.distance_transform_edt(yarn)
    k, j, i = np.indices(family.shape)
    unit = GRID[1] // 2
    phase_x, phase_y = 2 * np.pi * (i % unit) / unit, 2 * np.pi * (j % unit) / unit
    return {
        "family": family,
        "tilt_deg": tilt_deg,
        "volume": volume,
        "yarn": yarn,
        "z_pos": (k / (GRID[0] - 1))[yarn],
        "yarn_family": family[yarn],
        "fibre_tilt": tilt_deg[yarn],
        "distance": distance[yarn],
        "sin_x": np.sin(phase_x)[yarn],
        "cos_x": np.cos(phase_x)[yarn],
        "sin_y": np.sin(phase_y)[yarn],
        "cos_y": np.cos(phase_y)[yarn],
    }


def extract_run_features(stress, geom, is_shear, load_ratio, strain_vec):
    family, tilt_deg, volume, yarn = geom["family"], geom["tilt_deg"], geom["volume"], geom["yarn"]
    life, measures = initiation_life(stress, family, tilt_deg, volume, PLY_THICKNESS_MM)
    run_min = float(life[yarn].min())
    modes = ("nearest", "wrap", "wrap")
    neighbour_min = ndimage.minimum_filter(life, size=(3, 5, 5), mode=modes)
    neighbour_mean = ndimage.uniform_filter(life, size=(3, 5, 5), mode=modes)
    low = (life <= np.percentile(life[yarn], 3)).astype(float)
    neighbour_low = ndimage.uniform_filter(low, size=(3, 7, 7), mode=modes)
    rank = pd.Series(life[yarn]).rank(pct=True).to_numpy()
    n_yarn = int(yarn.sum())
    X = np.column_stack([
        life[yarn] - run_min,
        rank,
        measures["sigma_T"][yarn],
        measures["tau_L"][yarn],
        neighbour_min[yarn] - run_min,
        neighbour_mean[yarn] - run_min,
        neighbour_low[yarn],
        geom["z_pos"],
        geom["yarn_family"],
        geom["fibre_tilt"],
        geom["distance"],
        geom["sin_x"],
        geom["cos_x"],
        geom["sin_y"],
        geom["cos_y"],
        np.full(n_yarn, float(is_shear)),
        np.full(n_yarn, float(load_ratio)),
        np.full(n_yarn, float(strain_vec[0])),
        np.full(n_yarn, float(strain_vec[1])),
        np.full(n_yarn, float(strain_vec[2])),
    ]).astype(np.float32)
    return X, run_min


def evaluate_runs(score, labels, run_index, volume, yarn_mask, runs_to_use, life_col, df):
    rows = []
    for i in runs_to_use:
        m = run_index == i
        actual = labels[m]
        ml = select_top(score[m], volume, fraction=TARGET_FRACTION)
        phys = select_top(-life_col[m], volume, fraction=TARGET_FRACTION)
        rows.append({
            "run": int(i),
            "case_id": int(df["case_id"].iloc[i]),
            "driver_static": df["driver_static"].iloc[i],
            "iou_ml": iou(ml, actual),
            "iou_physics": iou(phys, actual),
            "tolerant_iou_ml": tolerant_iou(ml, actual, yarn_mask),
            "tolerant_iou_physics": tolerant_iou(phys, actual, yarn_mask),
        })
    return pd.DataFrame(rows)


def plot_example(actual, score, life, volume, yarn, family, case_id, regime, path):
    def project(selected):
        grid = np.zeros(yarn.shape, bool)
        grid[yarn] = selected
        return grid.any(axis=0)

    panels = [
        ("FE progressive simulation", project(actual)),
        ("ML crack map", project(select_top(score, volume, fraction=TARGET_FRACTION))),
        ("Physics baseline (no redistribution)", project(select_top(-life, volume, fraction=TARGET_FRACTION))),
    ]
    weft = (family == WEFT).any(axis=0)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(np.where(weft, 0.16, 0.0), cmap="Greys", vmin=0, vmax=1, origin="lower", extent=(0, 4, 0, 4))
        ax.imshow(np.ma.masked_where(~img, img), cmap="autumn", origin="lower", extent=(0, 4, 0, 4))
        ax.set(title=title, xlabel="x [mm]", ylabel="y [mm]")
    fig.suptitle(f"Test lug case_id={case_id} ({regime}): cracked yarn elements at 2% volume (grey: weft)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="feng497 train-lug-crack-map", description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", required=True, help="crack_growth.npz dosyasını içeren klasör veya dosya yolu")
    args = parser.parse_args(argv)
    started = time.perf_counter()

    df = load_split(create=True)
    data = load_npz(args.data_dir)
    npz_ids = np.asarray(data["case_id"], dtype=int)
    id_to_npz = {int(cid): idx for idx, cid in enumerate(npz_ids)}
    if not set(df["case_id"].astype(int)).issubset(id_to_npz):
        raise ValueError("crack_growth.npz içinde eksik case_id var.")

    geom = static_geometry_arrays(data)
    unit_stress = data["stress_per_unit_strain_MPa"]  # (3, 12, 48, 48, 6)
    strain_max = data["strain_max"]
    crack_state = data["crack_state"]
    yarn = geom["yarn"]
    volume = geom["volume"][yarn].astype(np.float64)
    is_shear_all = regime_mask(df)

    # Sansürlü koşuları (%2'ye ulaşmadan 1e7'de duranları) 3B %2 harita eğitiminden ayır.
    uncensored = df["growth_logN_2"].notna().to_numpy()
    print(f"Element özellikleri ve fizik kontrolü hesaplanıyor ({int(uncensored.sum())}/{len(df)} sansürsüz koşu)...",
          flush=True)

    features, labels, run_index = [], [], []
    phys_diffs = []
    used_rows = []
    for i, row in df.iterrows():
        nidx = id_to_npz[int(row["case_id"])]
        stress = np.tensordot(strain_max[nidx], unit_stress, axes=(0, 0))
        if not uncensored[i]:
            continue
        X_i, run_min = extract_run_features(
            stress, geom, is_shear_all[i], row["growth_load_ratio"], strain_max[nidx]
        )
        phys_diffs.append(abs(run_min - float(row["growth_first_crack_logN"])))
        y_i = (crack_state[nidx][yarn] == 2)
        features.append(X_i)
        labels.append(y_i)
        run_index.append(np.full(len(X_i), i, dtype=np.int32))
        used_rows.append(i)
        if len(used_rows) % 60 == 0:
            print(f"  {len(used_rows)}/{int(uncensored.sum())} koşu", flush=True)

    max_phys_diff = float(np.max(phys_diffs))
    mean_phys_diff = float(np.mean(phys_diffs))
    print(f"Fizik kontrolü |pred_first - growth_first_crack_logN|: ort={mean_phys_diff:.4f}, maks={max_phys_diff:.4f}",
          flush=True)

    X = np.concatenate(features)
    y = np.concatenate(labels)
    run_index = np.concatenate(run_index)
    is_test = (df["role"].to_numpy() == "test")[run_index]
    life_col = X[:, LUG_ELEMENT_FEATURES.index("life_minus_run_min")]

    print("Train koşularında 5 katlı GroupKFold CV...", flush=True)
    cv_score = np.empty(len(y), dtype=np.float32)
    train_idx = np.flatnonzero(~is_test)
    for learn, valid in GroupKFold(CV_SPLITS).split(train_idx, groups=run_index[train_idx]):
        clf = make_classifier().fit(X[train_idx[learn]], y[train_idx[learn]])
        cv_score[train_idx[valid]] = clf.predict_proba(X[train_idx[valid]])[:, 1]
    cv_table = evaluate_runs(cv_score, y, run_index, volume, yarn, np.unique(run_index[~is_test]), life_col, df)

    print("Son model eğitiliyor...", flush=True)
    clf = make_classifier().fit(X[~is_test], y[~is_test])
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"dataset_version": DATASET_VERSION, "features": list(LUG_ELEMENT_FEATURES), "model": clf},
                MAP_MODEL_FILE, compress=3)

    test_score = np.full(len(y), np.nan, dtype=np.float32)
    test_score[is_test] = clf.predict_proba(X[is_test])[:, 1]
    test_runs = np.unique(run_index[is_test])
    test_table = evaluate_runs(test_score, y, run_index, volume, yarn, test_runs, life_col, df)

    cv_table.to_csv(REPORTS_DIR / "crack_map_cv_results.csv", index=False)
    test_table.to_csv(REPORTS_DIR / "crack_map_test_results.csv", index=False)

    # Rejim bazlı özet tablo
    summary_rows = []
    for scope, tbl in (("cv_train", cv_table), ("test", test_table)):
        for group in ("all", "transverse", "shear"):
            sub = tbl if group == "all" else tbl.loc[tbl["driver_static"] == group]
            if len(sub) == 0:
                continue
            summary_rows.append({
                "scope": scope, "group": group, "n": int(len(sub)),
                "iou_ml": float(sub["iou_ml"].mean()),
                "iou_physics": float(sub["iou_physics"].mean()),
                "tolerant_iou_ml": float(sub["tolerant_iou_ml"].mean()),
                "tolerant_iou_physics": float(sub["tolerant_iou_physics"].mean()),
            })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(REPORTS_DIR / "crack_map_summary.csv", index=False)

    # İki rejim için medyan test örneği grafiği
    for regime in ("transverse", "shear"):
        sub = test_table.loc[test_table["driver_static"] == regime]
        if len(sub) == 0:
            continue
        med_row = sub.iloc[np.argsort(sub["iou_ml"].to_numpy())[len(sub) // 2]]
        r_idx = int(med_row["run"])
        m = run_index == r_idx
        plot_example(y[m], test_score[m], life_col[m], volume, yarn, geom["family"],
                     int(med_row["case_id"]), regime, REPORTS_DIR / f"test_crack_map_{regime}.png")

    meta = {
        "dataset_version": DATASET_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "duration_s": round(time.perf_counter() - started, 2),
        "n_runs_total": int(len(df)),
        "n_runs_uncensored": int(uncensored.sum()),
        "n_runs_censored_excluded": int((~uncensored).sum()),
        "n_test_evaluated": int(len(test_runs)),
        "physics_first_crack_mean_abs_diff_log10N": round(mean_phys_diff, 5),
        "physics_first_crack_max_abs_diff_log10N": round(max_phys_diff, 5),
        "results_sha256": sha256(RESULTS_FILE),
        "split_sha256": sha256(SPLIT_FILE),
        "model_sha256": sha256(MAP_MODEL_FILE),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "sklearn": sklearn.__version__},
    }
    MAP_METADATA_FILE.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== 3B Crack Map Özeti (%2 iplik hacmi) ===")
    print(summary_df.round(4).to_string(index=False))
    print(f"\nKaydedildi: {MAP_MODEL_FILE} ({meta['duration_s']:.1f} s)")


if __name__ == "__main__":
    main()
