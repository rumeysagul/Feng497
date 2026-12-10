"""Crack map modeli: crack %1'e ulaştığında hangi elementler çatlamış olur?

Kullanım:
    python -m feng497 train-crack-map --data-dir <woven_crack_dataset.npz klasörü>

Her iplik elementi için hasarsız stress'ten (tek linear FE çözümü) ve geometriden
özellikler çıkarılır (crack.element_features). Histogram gradient boosting
classifier, elementin %1 crack boyutunda çatlamış olma olasılığını öğrenir.

Bir run'ın tahmini haritası: olasılığı en yüksek elementler, iplik hacminin %1'ine
ulaşana kadar seçilir. Karşılaştırma (fizik baseline'ı): aynı seçim hasarsız
stress'ten hesaplanan initiation ömrüyle, yani stress redistribution olmadan.

Metrikler: IoU (tahmin ve gerçek çatlak kümelerinin örtüşmesi) ve 1 element
toleranslı IoU (komşu elemente düşen tahmin doğru sayılır).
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

from .crack import (
    DATASET_VERSION, ELEMENT_FEATURES, GRID, MODELS_DIR, REPORTS_DIR, element_features, load_npz,
    load_runs,
)

MAP_MODEL_FILE = MODELS_DIR / "crack_map_hgb.joblib"
MAP_METADATA_FILE = MODELS_DIR / "crack_map_model_info.json"
TARGET_SIZE = 0.01  # Simülasyon iplik hacminin %1'inde durur.
CV_SPLITS = 5


def make_classifier():
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=0)


def select_top(score, volume, fraction=TARGET_SIZE):
    """Skoru en yüksek elementleri hacimce fraction'a ulaşana kadar seç."""
    order = np.argsort(-score, kind="stable")
    cumulative = np.cumsum(volume[order]) / volume.sum()
    selected = np.zeros(len(score), dtype=bool)
    selected[order[:np.searchsorted(cumulative, fraction) + 1]] = True
    return selected


def iou(predicted, actual):
    return float((predicted & actual).sum() / (predicted | actual).sum())


def tolerant_iou(predicted, actual, yarn):
    """Tahmin, gerçek bir çatlağa (ya da tersi) 1 eleman komşuysa eşleşmiş sayılır."""
    grid_pred, grid_true = np.zeros(yarn.shape, bool), np.zeros(yarn.shape, bool)
    grid_pred[yarn], grid_true[yarn] = predicted, actual
    structure = np.ones((3, 3, 3), bool)

    def grow(x):
        padded = np.pad(x, ((1, 1), (0, 0), (0, 0)))
        wrapped = np.concatenate([padded[:, -1:], padded, padded[:, :1]], 1)
        wrapped = np.concatenate([wrapped[:, :, -1:], wrapped, wrapped[:, :, :1]], 2)
        return ndimage.binary_dilation(wrapped, structure)[1:-1, 1:-1, 1:-1]

    matched_pred = grid_pred & grow(grid_true)
    matched_true = grid_true & grow(grid_pred)
    hits = matched_pred.sum() + matched_true.sum()
    return float(hits / (grid_pred.sum() + grid_true.sum()))


def build_features(data, runs):
    features, labels, run_index, volumes, masks = [], [], [], [], []
    for i in range(len(runs)):
        X, yarn = element_features(
            data["stress_MPa"][i], data["yarn_family"][i], data["fibre_tilt_deg"][i],
            data["element_volume_mm3"][i], runs["T_mm"].iloc[i], runs["Smax_MPa"].iloc[i], runs["ratio"].iloc[i])
        features.append(X)
        labels.append(~np.isnan(data["log10_cycles_to_crack"][i][yarn]))
        run_index.append(np.full(len(X), i))
        volumes.append(data["element_volume_mm3"][i][yarn])
        masks.append(yarn)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(runs)} run", flush=True)
    return (np.concatenate(features), np.concatenate(labels), np.concatenate(run_index),
            np.concatenate(volumes), masks)


def evaluate(score, labels, run_index, volumes, masks, runs_to_use, life_column):
    rows = []
    for i in runs_to_use:
        m = run_index == i
        actual, volume = labels[m], volumes[m]
        ml = select_top(score[m], volume)
        physics = select_top(-life_column[m], volume)
        rows.append({"run": int(i), "iou_ml": iou(ml, actual), "iou_physics": iou(physics, actual),
                     "tolerant_iou_ml": tolerant_iou(ml, actual, masks[i]),
                     "tolerant_iou_physics": tolerant_iou(physics, actual, masks[i])})
    return pd.DataFrame(rows)


def plot_example(run, labels, score, life, volume, yarn, family, job, path):
    """Üstten görünüş: kalınlık boyunca herhangi bir elementi çatlamış hücreler."""
    def project(selected):
        grid = np.zeros(yarn.shape, bool)
        grid[yarn] = selected
        return grid.any(axis=0)

    panels = [("ANSYS progressive simulation", project(labels)),
              ("ML crack map", project(select_top(score, volume))),
              ("Physics baseline (no redistribution)", project(select_top(-life, volume)))]
    weft = (family == 3).any(axis=0)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    for ax, (title, image) in zip(axes, panels):
        ax.imshow(np.where(weft, 0.15, 0.0), cmap="Greys", vmin=0, vmax=1, origin="lower", extent=(0, 4, 0, 4))
        ax.imshow(np.ma.masked_where(~image, image), cmap="autumn", origin="lower", extent=(0, 4, 0, 4))
        ax.set(title=title, xlabel="x [mm] (load direction)", ylabel="y [mm]")
    fig.suptitle(f"Test job {job}: cracked elements at 1% yarn volume, top view (grey: weft yarns)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="feng497 train-crack-map", description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", required=True, help="woven_crack_dataset.npz dosyasının bulunduğu klasör")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    runs = load_runs()
    data = load_npz(args.data_dir)
    if data["yarn_family"].shape[1:] != GRID or data["yarn_family"].shape[0] != len(runs):
        raise ValueError("npz boyutu runs.csv ile uyuşmuyor.")
    print("Element özellikleri hesaplanıyor...", flush=True)
    X, y, run_index, volume, masks = build_features(data, runs)
    is_test = (runs["role"].to_numpy() == "test")[run_index]
    life = X[:, ELEMENT_FEATURES.index("life_minus_run_min")]

    print("Train runlarında 5 katlı GroupKFold CV...", flush=True)
    cv_score = np.empty(len(y))
    train_idx = np.flatnonzero(~is_test)
    for learn, valid in GroupKFold(CV_SPLITS).split(train_idx, groups=run_index[train_idx]):
        model = make_classifier().fit(X[train_idx[learn]], y[train_idx[learn]])
        cv_score[train_idx[valid]] = model.predict_proba(X[train_idx[valid]])[:, 1]
    cv_table = evaluate(cv_score, y, run_index, volume, masks, np.unique(run_index[~is_test]), life)

    model = make_classifier().fit(X[~is_test], y[~is_test])
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"dataset_version": DATASET_VERSION, "features": list(ELEMENT_FEATURES), "model": model},
                MAP_MODEL_FILE, compress=3)
    score = np.full(len(y), np.nan)
    score[is_test] = model.predict_proba(X[is_test])[:, 1]
    test_runs = np.unique(run_index[is_test])
    test_table = evaluate(score, y, run_index, volume, masks, test_runs, life)
    test_table.insert(1, "job", runs["job"].to_numpy()[test_table["run"]])
    test_table.to_csv(REPORTS_DIR / "crack_map_test_results.csv", index=False)
    cv_table.to_csv(REPORTS_DIR / "crack_map_cv_results.csv", index=False)

    probability = np.zeros((len(test_runs), *GRID), dtype=np.float16)
    for k, i in enumerate(test_runs):
        probability[k][masks[i]] = score[run_index == i]
    np.savez_compressed(REPORTS_DIR / "crack_map_test_probability.npz", job=runs["job"].to_numpy()[test_runs],
                        probability=probability)
    example = test_runs[np.argsort(test_table["iou_ml"].to_numpy())[len(test_runs) // 2]]
    m = run_index == example
    plot_example(example, y[m], score[m], life[m], volume[m], masks[example], data["yarn_family"][example],
                 int(runs["job"].iloc[example]), REPORTS_DIR / "test_crack_map.png")

    summary = {
        "cv_train_mean": cv_table.drop(columns="run").mean().round(4).to_dict(),
        "test_mean": test_table.drop(columns=["run", "job"]).mean().round(4).to_dict(),
    }
    metadata = {
        "dataset_version": DATASET_VERSION, "features": list(ELEMENT_FEATURES),
        "method": "HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=31, "
                  "l2_regularization=1.0); bir run'da olasılığı en yüksek elementler iplik hacminin %1'ine kadar seçilir.",
        "baseline": "Aynı seçim, hasarsız stress'ten hesaplanan initiation ömrüyle (stress redistribution yok).",
        "inputs": "Hasarsız linear elastic stress alanı (tek FE çözümü), iplik haritası, fiber eğimi, eleman "
                  "hacmi, kalınlık, Smax ve ratio.",
        "summary": summary, "example_job": int(runs["job"].iloc[example]),
        "n_train_runs": int((runs["role"] == "train").sum()), "n_test_runs": int(len(test_runs)),
        "model_sha256": sha256(MAP_MODEL_FILE), "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "sklearn": sklearn.__version__,
        "duration_s": round(time.perf_counter() - started, 1),
    }
    MAP_METADATA_FILE.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nOrtalama IoU (train CV ve 40 test run):")
    print(pd.DataFrame(summary).round(3).to_string())
    print(f"\nModel: {MAP_MODEL_FILE} ({MAP_MODEL_FILE.stat().st_size / 1e6:.1f} MB), "
          f"süre {metadata['duration_s']:.0f} s")


if __name__ == "__main__":
    main()
