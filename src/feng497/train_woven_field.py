"""Örgü hücresinin gerilme alanını öğren: PCA + GPR, sonra alandan yorulma hesabı.

Kullanım (veri paketinin data/ klasörünü içeren dizin):
    python -m feng497 train-woven-field --data-dir ~/Downloads/woven_dataset_v2

Her alan bloğu (ör. "exx yükünde sx") 65 536 elemanlık bir vektördür.
1. 800 eğitim hücresinde PCA ile 40 bileşene sıkıştırılır.
2. GPR çekirdeği ilk 8 bileşenden öğrenilir, sonra 40 bileşenin hepsine
   aynı çekirdekle uygulanır (delik kenarı modelindeki yaklaşımın aynısı).
3. Gerilme iki eksende ayrı öğrenilir: küresel eksen (alanı görmek, rijitlik) ve
   her elemanda ipliğin kendi ekseni (1 = fiber; yorulma). İplik ekseninde
   çözgü/atkı sınırındaki ani sıçramalar küçüktür. eyy yükü simetriyle tamamlanır;
   iplik haritası, fiber eğimi ve eleman hacmi de aynı yöntemle tahmin edilir.
4. 200 test hücresinde alan hatası ve tahmin edilen alandan hesaplanan
   ilk çatlak yükleri ANSYS + sağlayıcı yorulma sonuçlarıyla karşılaştırılır.
"""

import argparse
import hashlib
import json
import platform
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .paths import PROJECT_ROOT
from .woven import DATA_FILE, DATASET_VERSION, INPUT_COLUMNS, REPORTS_DIR, load_cells, make_features
from .woven_field import (
    COMPONENTS, LOCAL_COMPONENTS, FIELD_METADATA_FILE, FIELD_MODEL_FILE, FIELD_MODELS_DIR, FIELD_REPORTS_DIR, GRID,
    EYY_LOCAL_LEARNED, LEARNED_LOADS, LOADS, MATRIX, WARP, FieldBlock, block_names, fatigue_strengths,
    first_crack_loads, predict_fields, rotation_matrices, to_local,
)

N_COMPONENTS = 40
KERNEL_COMPONENTS = 8
BATCH = 20


def make_field_gpr():
    kernel = (ConstantKernel(1.0) * Matern(length_scale=np.ones(len(INPUT_COLUMNS)), nu=2.5)
              + WhiteKernel(1e-3, (1e-8, 1.0)))
    return make_pipeline(StandardScaler(), GaussianProcessRegressor(
        kernel=kernel, normalize_y=True, n_restarts_optimizer=1, random_state=0))


def fit_block(X, Y):
    """Bir alan bloğu için PCA + GPR; uyarı mesajlarını da döndürür."""
    pca = PCA(n_components=N_COMPONENTS, svd_solver="randomized", random_state=0).fit(Y)
    scores = pca.transform(Y)
    with threadpool_limits(limits=2), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        leading = make_field_gpr().fit(X, scores[:, :KERNEL_COMPONENTS])
        kernel = leading.steps[-1][1].kernel_
        model = clone(leading).set_params(
            gaussianprocessregressor__kernel=kernel, gaussianprocessregressor__optimizer=None).fit(X, scores)
    return FieldBlock(pca, model), pca.explained_variance_ratio_.sum(), str(kernel), [str(w.message) for w in caught]


def load_npz_fields(data_dir, cases, keep_global):
    """Alanları oku. Bellek için küresel gerilme yalnızca keep_global hücrelerinde (test) saklanır."""
    folder = Path(data_dir).expanduser() / "data"
    if not folder.is_dir():
        raise ValueError(f"{folder} bulunamadı. --data-dir, data/case_XXXX.npz içeren klasör olmalı.")
    n = len(cases)
    global_slot = np.full(n, -1)
    global_slot[keep_global] = np.arange(int(np.sum(keep_global)))
    out = {"stress": np.empty((int(np.sum(keep_global)), 3, 6, *GRID), np.float16),
           "global_slot": global_slot, "family": np.empty((n, *GRID), np.int8),
           "global": np.empty((n, len(LEARNED_LOADS), 6, *GRID), np.float16),
           "local": np.empty((n, len(LEARNED_LOADS), 6, *GRID), np.float16),
           "local_eyy": np.empty((n, len(EYY_LOCAL_LEARNED), *GRID), np.float16),
           "tilt": np.empty((n, *GRID), np.float32), "volume": np.empty((n, *GRID), np.float32),
           "C_GPa": np.empty((n, 3, 3))}
    for k, case in enumerate(cases):
        path = folder / f"case_{case:04d}.npz"
        if not path.is_file():
            raise ValueError(f"Eksik alan dosyası: {path}")
        with np.load(path) as data:
            stress = data["stress"]
            if global_slot[k] >= 0:
                out["stress"][global_slot[k]] = stress
            out["family"][k] = data["yarn_family"]
            out["tilt"][k] = data["fibre_tilt_deg"]
            out["volume"][k] = data["volume_mm3"]
            out["C_GPa"][k] = data["C_GPa"]
        rotation = rotation_matrices(out["family"][k], out["tilt"][k])
        for j, load in enumerate(LEARNED_LOADS):
            out["global"][k, j] = stress[LOADS.index(load)]
            out["local"][k, j] = to_local(stress[LOADS.index(load)].astype(np.float32), rotation)
        eyy_local = to_local(stress[LOADS.index("eyy")].astype(np.float32), rotation)
        for j, component in enumerate(EYY_LOCAL_LEARNED):
            out["local_eyy"][k, j] = eyy_local[LOCAL_COMPONENTS.index(component)]
        if (k + 1) % 200 == 0:
            print(f"  {k + 1}/{n} hücre okundu", flush=True)
    return out


def relative_l2(actual, predicted):
    actual = actual.reshape(len(actual), -1).astype(np.float64)
    predicted = predicted.reshape(len(predicted), -1).astype(np.float64)
    return np.linalg.norm(predicted - actual, axis=1) / np.linalg.norm(actual, axis=1)


def plot_slice(actual, predicted, family, case, path):
    """Orta kalınlıkta (z = 8) gerçek alan, ML alanı ve fark."""
    z = GRID[0] // 2
    rows = [("x çekme (exx), sx", LOADS.index("exx"), COMPONENTS.index("sx")),
            ("kayma (gxy), sxy", LOADS.index("gxy"), COMPONENTS.index("sxy"))]
    fig, axes = plt.subplots(len(rows), 3, figsize=(13, 8.5))
    for row, (title, load, comp) in zip(axes, rows):
        a, p = actual[load, comp, z].astype(np.float32), predicted[load, comp, z]
        limit = np.percentile(np.abs(a), 99.5)
        for ax, data, name, cmap, vmin in ((row[0], a, "ANSYS", "RdBu_r", -limit),
                                           (row[1], p, "ML tahmini", "RdBu_r", -limit),
                                           (row[2], np.abs(p - a), "Mutlak fark", "magma", 0)):
            image = ax.imshow(data, origin="lower", cmap=cmap, vmin=vmin, vmax=limit, extent=(0, 2, 0, 2))
            ax.contour(np.linspace(0, 2, 64), np.linspace(0, 2, 64), family[z] != MATRIX,
                       levels=[0.5], colors="k", linewidths=0.4)
            ax.set(title=f"{title} — {name}", xlabel="x [mm]", ylabel="y [mm]")
            fig.colorbar(image, ax=ax, shrink=0.8, label="MPa (birim şekil değiştirme 1e-3)")
    fig.suptitle(f"Test hücresi {case}, orta kalınlık kesiti (siyah çizgi: iplik sınırı)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="feng497 train-woven-field", description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", required=True,
                        help="woven_dataset_v2 klasörü (içinde data/case_XXXX.npz dosyaları olmalı)")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    cells = load_cells()
    train_mask = (cells["split"] == "train").to_numpy()
    X = make_features(cells)
    print(f"{len(cells)} hücrenin alan dosyaları okunuyor...", flush=True)
    fields = load_npz_fields(args.data_dir, cells["case"].to_numpy(), keep_global=~train_mask)
    FIELD_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIELD_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    X_train = X.loc[train_mask]

    targets = {}
    for j, load in enumerate(LEARNED_LOADS):
        for k, c in enumerate(COMPONENTS):
            targets[f"global_{load}_{c}"] = fields["global"][:, j, k]
    for j, load in enumerate(LEARNED_LOADS):
        for k, c in enumerate(LOCAL_COMPONENTS):
            targets[f"local_{load}_{c}"] = fields["local"][:, j, k]
    for j, c in enumerate(EYY_LOCAL_LEARNED):
        targets[f"local_eyy_{c}"] = fields["local_eyy"][:, j]
    targets["warp"] = fields["family"] == WARP
    targets["tilt"] = fields["tilt"]
    targets["volume"] = fields["volume"]
    if list(targets) != block_names():
        raise RuntimeError("Blok listesi woven_field.block_names ile eşleşmiyor.")
    blocks, block_info, all_warnings = {}, {}, []
    for number, (name, values) in enumerate(targets.items(), 1):
        Y = values[train_mask].reshape(train_mask.sum(), -1).astype(np.float32)
        blocks[name], explained, kernel, caught = fit_block(X_train, Y)
        block_info[name] = {"pca_aciklanan_varyans": float(explained), "kernel": kernel}
        all_warnings.extend(f"{name}: {m}" for m in caught)
        print(f"[{number}/{len(targets)}] {name}: PCA {explained:.3f} varyans", flush=True)
    strengths = fatigue_strengths()
    bundle = {"veri_surumu": DATASET_VERSION, "girdiler_sirayla": list(INPUT_COLUMNS),
              "blocks": blocks, "fatigue_strengths": strengths}
    joblib.dump(bundle, FIELD_MODEL_FILE)
    print(f"Model kaydedildi: {FIELD_MODEL_FILE} ({FIELD_MODEL_FILE.stat().st_size / 1e6:.0f} MB)", flush=True)

    # 200 ayrılmış test hücresi: alan hatası ve alandan yorulma.
    test_index = np.flatnonzero(~train_mask)
    field_rows, crack_rows, geometry = [], [], {"family_dogruluk": [], "tilt_MAE_deg": [], "hacim_bagil": [],
                                                 "C11_yuzde": [], "C12_yuzde": [], "C66_yuzde": []}
    l2 = {(load, c): [] for load in LOADS for c in COMPONENTS}
    l2_local = {(load, c): [] for load in LEARNED_LOADS for c in COMPONENTS}
    example = test_index[0]
    reloaded = joblib.load(FIELD_MODEL_FILE)
    for start in range(0, len(test_index), BATCH):
        idx = test_index[start:start + BATCH]
        with threadpool_limits(limits=2):
            predicted = predict_fields(reloaded, X.iloc[idx])
        actual = fields["stress"][fields["global_slot"][idx]]
        for li, load in enumerate(LOADS):
            for ci, comp in enumerate(COMPONENTS):
                l2[(load, comp)].extend(relative_l2(actual[:, li, ci], predicted["stress"][:, li, ci]))
        for lj, load in enumerate(LEARNED_LOADS):
            for ci, comp in enumerate(COMPONENTS):
                l2_local[(load, comp)].extend(relative_l2(
                    fields["local"][idx, lj, ci], predicted["local"][:, LOADS.index(load), ci]))
        for j, k in enumerate(idx):
            yarn = fields["family"][k] != MATRIX
            geometry["family_dogruluk"].append(float((predicted["family"][j] == fields["family"][k]).mean()))
            geometry["tilt_MAE_deg"].append(float(np.abs(predicted["tilt"][j] - fields["tilt"][k])[yarn].mean()))
            geometry["hacim_bagil"].append(float(relative_l2(fields["volume"][k][None], predicted["volume"][j][None])[0]))
            for name, (r, c) in {"C11_yuzde": (0, 0), "C12_yuzde": (0, 1), "C66_yuzde": (2, 2)}.items():
                geometry[name].append(100 * abs(predicted["C_GPa"][j][r, c] / fields["C_GPa"][k][r, c] - 1))
            loads = first_crack_loads(predicted["local"][j], predicted["family"][j], predicted["volume"][j],
                                      predicted["C_GPa"][j], strengths)
            crack_rows.append({"case": int(cells["case"].iloc[k]), **loads})
            if k == example:
                plot_slice(actual[j], predicted["stress"][j], fields["family"][k], int(cells["case"].iloc[k]),
                           FIELD_REPORTS_DIR / "test_field_slice.png")
        print(f"  test {min(start + BATCH, len(test_index))}/{len(test_index)}", flush=True)

    for (load, comp), values in l2.items():
        field_rows.append({"eksen": "kuresel", "yuk": load, "bilesen": comp,
                           "ortalama_bagil_L2_yuzde": 100 * np.mean(values),
                           "P90_bagil_L2_yuzde": 100 * np.percentile(values, 90)})
    local_names = dict(zip(COMPONENTS, LOCAL_COMPONENTS))
    for (load, comp), values in l2_local.items():
        if not values:
            continue
        field_rows.append({"eksen": "iplik", "yuk": load, "bilesen": local_names[comp],
                           "ortalama_bagil_L2_yuzde": 100 * np.mean(values),
                           "P90_bagil_L2_yuzde": 100 * np.percentile(values, 90)})
    field_results = pd.DataFrame(field_rows)
    field_results.to_csv(FIELD_REPORTS_DIR / "test_field_errors.csv", index=False)
    geometry_summary = {k: float(np.mean(v)) for k, v in geometry.items()}

    predicted_cracks = pd.DataFrame(crack_rows)
    truth = cells.set_index("case").loc[predicted_cracks["case"]]
    scalar_file = REPORTS_DIR / "test_results.csv"
    scalar = pd.read_csv(scalar_file).set_index("hedef") if scalar_file.is_file() else None
    crack_results = []
    for column in predicted_cracks.columns.drop("case"):
        actual = truth[column].to_numpy()
        error = 100 * np.abs(predicted_cracks[column].to_numpy() / actual - 1)
        row = {"hedef": column, "alandan_ortalama_yuzde_hata": error.mean(), "alandan_maksimum_yuzde_hata": error.max()}
        path_for_scalar = column.replace("_y_", "_x_")
        if scalar is not None and path_for_scalar in scalar.index:
            row["skaler_GPR_ortalama_yuzde_hata"] = scalar.loc[path_for_scalar, "ortalama_yuzde_hata"]
        crack_results.append(row)
    crack_results = pd.DataFrame(crack_results)
    crack_results.to_csv(FIELD_REPORTS_DIR / "test_crack_loads_from_field.csv", index=False)
    predicted_cracks.to_csv(FIELD_REPORTS_DIR / "test_crack_predictions_from_field.csv", index=False)

    metadata = {
        "veri_surumu": DATASET_VERSION, "girdiler_sirayla": list(INPUT_COLUMNS),
        "yontem": f"Her blok için PCA ({N_COMPONENTS} bileşen, float16 saklanır) + GPR Matérn 5/2 ARD; "
                  f"çekirdek ilk {KERNEL_COMPONENTS} bileşenden öğrenilip tüm bileşenlere uygulanır. "
                  "Gerilmeler iplik ekseninde (1 = fiber) öğrenilir; reçinede küresel eksen kullanılır.",
        "ogrenilen_bloklar": list(targets),
        "eyy_iplik_ekseni": "s11, s22, s33, s12 simetriyle; s23 ve s13 ayrıca öğrenilir.",
        "simetri": "eyy alanı exx alanının z ekseni etrafında 90° döndürülmüşüdür (dengeli örgü); atkı haritası "
                   "çözgü haritasından aynı dönmeyle türetilir. Gerçek alanlarda doğrulandı: yorulma yüklerinde "
                   "en büyük fark %0.1.",
        "rijitlik": "C, tahmin edilen alanın hacim ağırlıklı ortalamasından hesaplanır.",
        "yorulma": "Sağlayıcının yöntemi (Shokrieh–Lessard + Hashin–Rotem, R = 0.1, yalnızca iplikler); "
                   "gerçek ANSYS alanlarına uygulandığında results.csv değerlerini %0.05 içinde verir.",
        "yorulma_dayanimlari_MPa": {k: [round(v, 3) for v in vals] for k, vals in strengths.items()},
        "blok_bilgileri": block_info,
        "test_geometri_ozet": geometry_summary,
        "egitim_ornek_sayisi": int(train_mask.sum()), "test_ornek_sayisi": int((~train_mask).sum()),
        "egitim_zamani_utc": datetime.now(timezone.utc).isoformat(),
        "veri_yolu": DATA_FILE.relative_to(PROJECT_ROOT).as_posix(), "veri_sha256": sha256(DATA_FILE),
        "model_sha256": sha256(FIELD_MODEL_FILE),
        "python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__,
        "sure_saniye": round(time.perf_counter() - started, 1),
    }
    FIELD_METADATA_FILE.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    (FIELD_REPORTS_DIR / "training_warnings.txt").write_text(
        "\n".join(all_warnings) if all_warnings else "Eğitim uyarısı yok.\n", encoding="utf-8")

    print("\nTest alan hatası, küresel eksen (ortalama bağıl L2, %):")
    globals_ = field_results.loc[field_results["eksen"] == "kuresel"]
    print(globals_.pivot(index="bilesen", columns="yuk", values="ortalama_bagil_L2_yuzde")
          .loc[list(COMPONENTS), list(LOADS)].round(2).to_string())
    print("\nTest alan hatası, iplik ekseni (öğrenilen bloklar, %):")
    print(field_results.loc[field_results["eksen"] == "iplik"].pivot(
        index="bilesen", columns="yuk", values="ortalama_bagil_L2_yuzde").round(2).to_string())
    print("\nGeometri ve rijitlik:", {k: round(v, 4) for k, v in geometry_summary.items()})
    main_rows = crack_results["hedef"].str.startswith("crack_1pct_vol") | crack_results["hedef"].str.startswith(
        "first_crack")
    print("\nAlandan hesaplanan ilk çatlak yükleri (yüzde hata):")
    print(crack_results.loc[main_rows].round(2).to_string(index=False))
    print(f"\nSüre: {metadata['sure_saniye']:.0f} s")


if __name__ == "__main__":
    main()
