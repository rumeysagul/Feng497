"""Örgü hücresinde rijitlik, statik ilk çatlak ve yorulma yüklerini öğren.

Akış:
1. Yalnızca 800 eğitim hücresinde 5 katlı CV: GPR ve doğrusal regresyon referansı.
2. Yorulma için iki yöntem CV ile karşılaştırılır:
   - "oran": statik GPR tahmini × eğitimdeki ortalama yorulma/statik oranı,
   - "doğrudan": yorulma yükü için ayrı GPR.
   Her hedef için CV hatası düşük olan yöntem seçilir. Test bu seçime katılmaz.
3. Son modeller 800 hücreyle eğitilir, 200 test hücresinde bir kez değerlendirilir.
"""

import hashlib
import json
import platform
import time
import warnings
from datetime import datetime, timezone

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from .paths import PROJECT_ROOT
from .woven import (
    CRACK_DEFINITIONS, DATA_FILE, DATASET_VERSION, DEFINITION_LABELS, FATIGUE_LEVELS, FATIGUE_TARGETS,
    INPUT_COLUMNS, LOAD_PATH_LABELS, LOAD_PATHS, MAIN_DEFINITION, METADATA_FILE, MODEL_FILE, MODELS_DIR,
    REPORTS_DIR, SPLIT_FILE, STATIC_TARGETS, STIFFNESS_TARGETS, LightGPR, crack_column, load_cells,
    make_features, make_woven_gpr,
)

CV_SPLITS = 5
CV_RANDOM_STATE = 42


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    percentage = 100.0 * np.abs(actual - predicted) / np.abs(actual)
    return {
        "n": len(actual),
        "MAE": float(mean_absolute_error(actual, predicted)),
        "R2": float(r2_score(actual, predicted)),
        "ortalama_yuzde_hata": float(percentage.mean()),
        "P95_yuzde_hata": float(np.percentile(percentage, 95)),
        "maksimum_yuzde_hata": float(percentage.max()),
    }


def fit_one(estimator, X, y):
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = clone(estimator).fit(X, y)
    return model, [f"{w.category.__name__}: {w.message}" for w in caught]


def cross_validate(target, X, y, folds):
    """Bir hedef için GPR ve doğrusal regresyon CV tahminleri."""
    out = {"GPR": np.empty(len(y)), "Linear Regression": np.empty(len(y))}
    messages = []
    for number, (learning, validation) in enumerate(folds, 1):
        gp, caught = fit_one(make_woven_gpr(), X.iloc[learning], y.iloc[learning])
        out["GPR"][validation] = gp.predict(X.iloc[validation])
        lr = LinearRegression().fit(X.iloc[learning], y.iloc[learning])
        out["Linear Regression"][validation] = lr.predict(X.iloc[validation])
        messages.extend(f"{target} CV {number}: {m}" for m in caught)
    return target, out, messages


def fit_final(target, X, y):
    model, caught = fit_one(make_woven_gpr(), X, y)
    light = LightGPR(model)
    with threadpool_limits(limits=1):
        np.testing.assert_allclose(light.predict(X), model.predict(X), rtol=1e-10)
    kernel = str(model.regressor_.named_steps["gaussianprocessregressor"].kernel_)
    return target, light, kernel, [f"{target} son eğitim: {m}" for m in caught]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fatigue_static_pairs():
    for path in LOAD_PATHS:
        for definition in CRACK_DEFINITIONS:
            for level in FATIGUE_LEVELS:
                yield crack_column(definition, path, level), crack_column(definition, path)


def predict_bundle(bundle, cells):
    """Kaydedilmiş paketle tüm hedefleri tahmin et (predict_woven ile ortak)."""
    X = make_features(cells)
    result = pd.DataFrame(index=cells.index)
    with threadpool_limits(limits=1):
        for target, model in bundle["models"].items():
            result[target] = model.predict(X)
    for fatigue, static in fatigue_static_pairs():
        if bundle["fatigue_method"][fatigue] == "oran":
            result[fatigue] = result[static] * bundle["fatigue_ratio"][fatigue]
    if not np.isfinite(result.to_numpy()).all() or (result <= 0).any().any():
        raise ValueError("Model geçerli pozitif tahmin üretmedi.")
    return result


def plot_test(predictions, path, level, filename, title):
    fig, axes = plt.subplots(1, len(LOAD_PATHS), figsize=(15, 5))
    for ax, load_path in zip(axes, LOAD_PATHS):
        column = crack_column(MAIN_DEFINITION, load_path, level)
        actual = predictions[f"{column}__gercek"]
        predicted = predictions[f"{column}__tahmin"]
        limits = [0.95 * min(actual.min(), predicted.min()), 1.05 * max(actual.max(), predicted.max())]
        ax.scatter(actual, predicted, s=18, alpha=0.7)
        ax.plot(limits, limits, "--", color="#555555")
        ax.set(xlim=limits, ylim=limits, xlabel="ANSYS + yorulma modeli [MPa]", ylabel="ML tahmini [MPa]",
               title=LOAD_PATH_LABELS[load_path])
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.2)
    fig.suptitle(f"{title} — {DEFINITION_LABELS[MAIN_DEFINITION]}, 200 test hücresi")
    fig.tight_layout()
    fig.savefig(path / filename, dpi=150)
    plt.close(fig)


def main():
    started = time.perf_counter()
    cells = load_cells()
    train = cells.loc[cells["split"] == "train"].reset_index(drop=True)
    test = cells.loc[cells["split"] == "test"].reset_index(drop=True)
    X = make_features(train)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    config = {
        "veri_surumu": DATASET_VERSION,
        "girdiler_sirayla": list(INPUT_COLUMNS),
        "yontem": "StandardScaler + GPR Matérn 5/2 ARD + WhiteKernel(<=1), log/exp hedef; her hedefe ayrı model",
        "n_restarts_optimizer": 2,
        "cv_n_splits": CV_SPLITS, "cv_random_state": CV_RANDOM_STATE,
        "ayrim": "split.csv: %80 eğitim / %20 test, random_state=42",
        "yorulma_secimi": "Her yorulma hedefinde 'oran' ve 'doğrudan' yöntemlerinden eğitim içi CV "
                          "ortalama yüzde hatası düşük olan seçilir. Test seçime katılmaz.",
        "y_yolu": "Dengeli örgüde y yükü x ile aynı sonucu verir (README 4d); y için x modeli kullanılır.",
    }
    (REPORTS_DIR / "training_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")

    learned = [*STIFFNESS_TARGETS, *STATIC_TARGETS, *FATIGUE_TARGETS]
    folds = list(KFold(n_splits=CV_SPLITS, shuffle=True, random_state=CV_RANDOM_STATE).split(X))
    print(f"{len(learned)} hedef için 5 katlı CV ({len(train)} eğitim hücresi)...", flush=True)
    cv_runs = Parallel(n_jobs=-1, verbose=5)(
        delayed(cross_validate)(t, X, train[t], folds) for t in learned)
    oof = {target: out for target, out, _ in cv_runs}
    all_warnings = [m for *_, messages in cv_runs for m in messages]

    cv_rows = []
    for target in learned:
        for model_name, predicted in oof[target].items():
            cv_rows.append({"hedef": target, "model": model_name, **metrics(train[target], predicted)})

    # Yorulma: "oran" yönteminin CV tahmini, oran yalnızca öğrenme katlarından hesaplanır.
    fatigue_method, fatigue_ratio, comparison = {}, {}, []
    for fatigue, static in fatigue_static_pairs():
        ratio_oof = np.empty(len(train))
        for learning, validation in folds:
            ratio = float((train[fatigue].iloc[learning] / train[static].iloc[learning]).mean())
            ratio_oof[validation] = oof[static]["GPR"][validation] * ratio
        scores = {
            "oran": metrics(train[fatigue], ratio_oof),
            "dogrudan": metrics(train[fatigue], oof[fatigue]["GPR"]),
        }
        cv_rows.append({"hedef": fatigue, "model": "Statik GPR × oran", **scores["oran"]})
        best = min(scores, key=lambda k: scores[k]["ortalama_yuzde_hata"])
        fatigue_method[fatigue] = best
        fatigue_ratio[fatigue] = float((train[fatigue] / train[static]).mean())
        comparison.append({
            "hedef": fatigue, "oran_ortalamasi": fatigue_ratio[fatigue],
            "oran_std": float((train[fatigue] / train[static]).std()),
            "CV_yuzde_hata_oran": scores["oran"]["ortalama_yuzde_hata"],
            "CV_yuzde_hata_dogrudan": scores["dogrudan"]["ortalama_yuzde_hata"],
            "secilen": best,
        })
    cv_results = pd.DataFrame(cv_rows)
    cv_results.to_csv(REPORTS_DIR / "cv_results.csv", index=False)
    pd.DataFrame(comparison).to_csv(REPORTS_DIR / "fatigue_method_comparison.csv", index=False)

    # Son modeller: rijitlik, statik ve doğrudan yöntemin seçildiği yorulma hedefleri.
    final_targets = [*STIFFNESS_TARGETS, *STATIC_TARGETS,
                     *(t for t in FATIGUE_TARGETS if fatigue_method[t] == "dogrudan")]
    print(f"\n{len(final_targets)} son model {len(train)} hücreyle eğitiliyor...", flush=True)
    finals = Parallel(n_jobs=-1, verbose=5)(delayed(fit_final)(t, X, train[t]) for t in final_targets)
    models = {target: model for target, model, _, _ in finals}
    kernels = {target: kernel for _, _, kernel, _ in finals}
    all_warnings.extend(m for *_, messages in finals for m in messages)
    bundle = {
        "veri_surumu": DATASET_VERSION, "girdiler_sirayla": list(INPUT_COLUMNS),
        "models": models, "fatigue_method": fatigue_method, "fatigue_ratio": fatigue_ratio,
    }
    joblib.dump(bundle, MODEL_FILE, compress=3)
    reloaded = joblib.load(MODEL_FILE)

    # Ayrılmış 200 test hücresi yalnızca burada kullanılır.
    predicted = predict_bundle(bundle, test)
    pd.testing.assert_frame_equal(predicted, predict_bundle(reloaded, test), rtol=1e-12, atol=1e-12)
    test_rows, long_tables = [], []
    for target in learned:
        test_rows.append({"hedef": target, **metrics(test[target], predicted[target])})
        long_tables.append(pd.DataFrame({
            "case": test["case"], "hedef": target, "gercek": test[target], "tahmin": predicted[target],
            "yuzde_hata": 100.0 * (predicted[target] - test[target]).abs() / test[target],
        }))
    test_results = pd.DataFrame(test_rows)
    test_results.to_csv(REPORTS_DIR / "test_results.csv", index=False)
    pd.concat(long_tables, ignore_index=True).to_csv(REPORTS_DIR / "test_predictions.csv", index=False)

    wide = pd.DataFrame({"case": test["case"]})
    for target in learned:
        wide[f"{target}__gercek"] = test[target]
        wide[f"{target}__tahmin"] = predicted[target]
    plot_test(wide, REPORTS_DIR, "static", "test_static_first_crack.png", "Statik ilk çatlak yükü")
    plot_test(wide, REPORTS_DIR, "1e6", "test_fatigue_1e6.png", "10⁶ çevrimde ilk çatlak yükü")

    metadata = {
        **config,
        "egitim_zamani_utc": datetime.now(timezone.utc).isoformat(),
        "veri_yolu": DATA_FILE.relative_to(PROJECT_ROOT).as_posix(),
        "veri_sha256": sha256(DATA_FILE), "ayrim_sha256": sha256(SPLIT_FILE),
        "model_sha256": sha256(MODEL_FILE),
        "egitim_ornek_sayisi": len(train), "test_ornek_sayisi": len(test),
        "egitim_case_ids": train["case"].tolist(),
        "girdi_egitim_araliklari": {c: {"min": float(X[c].min()), "max": float(X[c].max())}
                                    for c in INPUT_COLUMNS},
        "kayitli_modeller": final_targets,
        "yorulma_yontemi": fatigue_method,
        "yorulma_orani": fatigue_ratio,
        "ogrenilen_kerneller": kernels,
        "kapsam": "T300/BSL914C düz örgü tek katman birim hücresi, s = 2 mm; doğrusal elastik; "
                  "ilk çatlak (Hashin–Rotem, iplikler); R = 0.1 sabit genlikli orantılı yükleme.",
        "sinirlar": "Tahmin, veri sağlayıcısının FE + yorulma modelini yeniden üretir; fiziksel deney "
                    "doğrulaması değildir. Sağlayıcıya göre ilk çatlak ölçümlere göre 1.5–3 kat erken "
                    "(muhafazakâr). Çatlak ilerlemesi ve reçine cepleri kapsam dışıdır.",
        "python": platform.python_version(), "sklearn": sklearn.__version__,
        "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__,
        "kaynak_kod_sha256": {f"src/feng497/{n}": sha256(PROJECT_ROOT / "src" / "feng497" / n)
                              for n in ("woven.py", "train_woven.py")},
        "sure_saniye": round(time.perf_counter() - started, 1),
    }
    METADATA_FILE.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    (REPORTS_DIR / "training_warnings.txt").write_text(
        "\n".join(all_warnings) if all_warnings else "Eğitim uyarısı yok.\n", encoding="utf-8")

    main_rows = [*STIFFNESS_TARGETS, *(crack_column(MAIN_DEFINITION, p, n)
                                       for p in LOAD_PATHS for n in ("static", *FATIGUE_LEVELS))]
    gpr_cv = cv_results.loc[cv_results["model"] == "GPR"].set_index("hedef")
    lr_cv = cv_results.loc[cv_results["model"] == "Linear Regression"].set_index("hedef")
    summary = test_results.set_index("hedef").loc[main_rows, ["ortalama_yuzde_hata", "maksimum_yuzde_hata", "R2"]]
    summary.insert(0, "CV_GPR_%", gpr_cv.loc[main_rows, "ortalama_yuzde_hata"])
    summary.insert(1, "CV_dogrusal_%", lr_cv.loc[main_rows, "ortalama_yuzde_hata"])
    print("\nAna hedefler (yüzde hatalar):")
    print(summary.round(3).to_string())
    print("\nYorulma yöntemi seçimi:")
    print(pd.DataFrame(comparison).round(4).to_string(index=False))
    print(f"\nModel: {MODEL_FILE} ({MODEL_FILE.stat().st_size / 1e6:.1f} MB)")
    print(f"Süre: {metadata['sure_saniye']:.0f} s; uyarı: {len(all_warnings)}")


if __name__ == "__main__":
    main()
