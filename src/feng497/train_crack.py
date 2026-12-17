"""Crack growth curve ve forecast modelleri (GPR).

1. Growth curve: geometri + yükten, ilk çatlağın ve %0.1, %0.25, %0.5, %0.75, %1
   crack boyutlarına ulaşılan log10 N değerleri. Her nokta için ayrı GPR; tahminler
   artan olacak şekilde birleştirilir (kümülatif maksimum).
   İki input seti: "geometry" (FE gerekmez) ve "geometry_ratio" (bir statik FE
   çözümünden Smax / static_1pct_load oranı da girer).
2. Forecast: crack şu an X% boyutundaysa ve bu boyuta log10 N_obs'ta ulaşıldıysa,
   daha büyük bir boyuta ne zaman ulaşılır? Hedef = log10 N_hedef - log10 N_obs.
   Baseline: eğitimdeki ortalama aralık ve gözlemsiz growth curve modeli.

Model seçimi ve karşılaştırmalar yalnızca 150 train run'ında 5 katlı CV ile yapılır;
sağlayıcının 40 test run'ı en sonda bir kez kullanılır.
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
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .crack import (
    CRACK_SIZES_PCT, CURVE_COLUMNS, CURVES_FILE, DATASET_VERSION, INPUT_SETS, MODELS_DIR, REPORTS_DIR, RUNS_FILE,
    load_curves, make_features,
)

MODEL_FILE = MODELS_DIR / "crack_growth_gpr.joblib"
METADATA_FILE = MODELS_DIR / "model_info.json"
CV_SPLITS = 5
CV_RANDOM_STATE = 42
FORECAST_INPUT_SET = "geometry"
OBSERVED_SIZES_PCT = (0.1, 0.25, 0.5)


def size_column(size):
    return f"logN_{size:g}pct"


FORECAST_PAIRS = tuple((obs, target) for obs in OBSERVED_SIZES_PCT for target in CRACK_SIZES_PCT if target > obs)


def make_crack_gpr(n_features):
    kernel = (ConstantKernel(1.0) * Matern(length_scale=np.ones(n_features), nu=2.5)
              + WhiteKernel(1e-2, (1e-6, 10.0)))
    return make_pipeline(StandardScaler(), GaussianProcessRegressor(
        kernel=kernel, normalize_y=True, n_restarts_optimizer=3, random_state=0))


def metrics(actual, predicted):
    error = np.asarray(predicted, float) - np.asarray(actual, float)
    factor = 10 ** np.abs(error)
    return {
        "n": int(len(error)),
        "mae_log10N": float(np.abs(error).mean()),
        "median_factor": float(np.median(factor)),
        "p90_factor": float(np.percentile(factor, 90)),
        "max_abs_error_log10N": float(np.abs(error).max()),
    }


def fit_quiet(model, X, y):
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted = clone(model).fit(X, y)
    return fitted, [f"{w.category.__name__}: {w.message}" for w in caught]


def forecast_features(frame, observed_size):
    X = make_features(frame, FORECAST_INPUT_SET)
    X["logN_observed"] = frame[size_column(observed_size)].to_numpy(dtype=float)
    return X


def monotone(curve):
    """Growth curve tahminlerini crack boyutu boyunca azalmayan hale getir."""
    return np.maximum.accumulate(np.asarray(curve, dtype=float), axis=1)


def cv_job(name, X, y, folds):
    """Bir hedef için GPR ve doğrusal regresyon CV tahminleri."""
    gpr, linear, messages = np.empty(len(y)), np.empty(len(y)), []
    for number, (learn, valid) in enumerate(folds, 1):
        model, caught = fit_quiet(make_crack_gpr(X.shape[1]), X.iloc[learn], y.iloc[learn])
        gpr[valid] = model.predict(X.iloc[valid])
        linear[valid] = LinearRegression().fit(X.iloc[learn], y.iloc[learn]).predict(X.iloc[valid])
        messages += [f"{name} CV {number}: {m}" for m in caught]
    return name, gpr, linear, messages


def final_job(name, X, y):
    model, caught = fit_quiet(make_crack_gpr(X.shape[1]), X, y)
    kernel = str(model.steps[-1][1].kernel_)
    return name, model, kernel, [f"{name} final: {m}" for m in caught]


def predict_curve(bundle, frame, input_set):
    X = make_features(frame, input_set)
    with threadpool_limits(limits=1):
        raw = np.column_stack([bundle["curve"][input_set][c].predict(X) for c in CURVE_COLUMNS])
    return pd.DataFrame(monotone(raw), columns=list(CURVE_COLUMNS), index=frame.index)


def predict_forecast(bundle, frame, observed_size, target_size):
    model = bundle["forecast"][f"{observed_size:g}->{target_size:g}"]
    X = forecast_features(frame, observed_size)
    with threadpool_limits(limits=1):
        gap = np.maximum(model.predict(X), 0.0)
    return X["logN_observed"].to_numpy() + gap


def plot_curves(test, predicted, path):
    """Seçilmiş test runlarında gerçek ve tahmin edilen growth curve."""
    sizes = np.array([0.0, *CRACK_SIZES_PCT])
    picks = test.sort_values("Smax_MPa").index[np.linspace(0, len(test) - 1, 6).astype(int)]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharey=True)
    for ax, idx in zip(axes.flat, picks):
        ax.plot(test.loc[idx, list(CURVE_COLUMNS)], sizes, "o-", color="#16213A", label="ANSYS simulation")
        ax.plot(predicted.loc[idx, list(CURVE_COLUMNS)], sizes, "s--", color="#E07A2F", label="ML prediction")
        ax.set(title=f"Job {int(test.loc[idx, 'job'])}, Smax = {test.loc[idx, 'Smax_MPa']:.0f} MPa",
               xlabel="log10 N (cycles)", ylabel="Cracked yarn volume [%]")
        ax.grid(alpha=0.25)
    axes.flat[0].legend(loc="upper left")
    fig.suptitle("Crack growth curves of held-out test runs (geometry + load input)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_forecast(table, path):
    rows = table.loc[table["target_pct"] == 1.0].sort_values("observed_pct")
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9, 5.2))
    width = 0.27
    ax.bar(x - width, rows["test_mae_constant_gap"], width, label="Constant gap baseline", color="#B8BDC9")
    ax.bar(x, rows["test_mae_curve_model"], width, label="Growth curve model (no observation)", color="#2F6DA3")
    ax.bar(x + width, rows["test_mae_forecast"], width, label="Forecast model", color="#E07A2F")
    ax.set_xticks(x, [f"observed at {s:g}%" for s in rows["observed_pct"]])
    ax.set(ylabel="Test MAE in log10 N", title="Forecasting when the crack reaches 1% of yarn volume")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    started = time.perf_counter()
    cells = load_curves()
    train = cells.loc[cells["role"] == "train"].reset_index(drop=True)
    test = cells.loc[cells["role"] == "test"].reset_index(drop=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    folds_cache = {}

    def folds_for(n):
        if n not in folds_cache:
            folds_cache[n] = list(KFold(CV_SPLITS, shuffle=True, random_state=CV_RANDOM_STATE).split(np.arange(n)))
        return folds_cache[n]

    jobs, finals = [], []
    for input_set in INPUT_SETS:
        for column in CURVE_COLUMNS:
            ok = train[column].notna().to_numpy()
            X, y = make_features(train.loc[ok], input_set).reset_index(drop=True), train.loc[ok, column].reset_index(drop=True)
            name = f"curve|{input_set}|{column}"
            jobs.append(delayed(cv_job)(name, X, y, folds_for(len(y))))
            finals.append(delayed(final_job)(name, X, y))
    for observed, target in FORECAST_PAIRS:
        ok = train[size_column(target)].notna().to_numpy()
        X = forecast_features(train.loc[ok], observed).reset_index(drop=True)
        y = (train.loc[ok, size_column(target)] - train.loc[ok, size_column(observed)]).reset_index(drop=True)
        name = f"forecast|{observed:g}->{target:g}"
        jobs.append(delayed(cv_job)(name, X, y, folds_for(len(y))))
        finals.append(delayed(final_job)(name, X, y))
    print(f"{len(jobs)} model için 5 katlı CV ({len(train)} train run)...", flush=True)
    cv_results = Parallel(n_jobs=-1)(jobs)
    cv_out = {name: (gpr, linear) for name, gpr, linear, _ in cv_results}
    warnings_log = [m for *_, msgs in cv_results for m in msgs]
    final_out = Parallel(n_jobs=-1)(finals)
    models = {name: model for name, model, _, _ in final_out}
    kernels = {name: kernel for name, _, kernel, _ in final_out}
    warnings_log += [m for *_, msgs in final_out for m in msgs]

    bundle = {"dataset_version": DATASET_VERSION, "input_sets": {k: list(v) for k, v in INPUT_SETS.items()},
              "curve": {s: {c: models[f"curve|{s}|{c}"] for c in CURVE_COLUMNS} for s in INPUT_SETS},
              "forecast": {f"{o:g}->{t:g}": models[f"forecast|{o:g}->{t:g}"] for o, t in FORECAST_PAIRS}}
    joblib.dump(bundle, MODEL_FILE, compress=3)
    bundle = joblib.load(MODEL_FILE)

    # CV tablosu (yalnızca train).
    cv_rows = []
    for input_set in INPUT_SETS:
        for column in CURVE_COLUMNS:
            ok = train[column].notna()
            gpr, linear = cv_out[f"curve|{input_set}|{column}"]
            for model_name, values in (("GPR", gpr), ("Linear Regression", linear)):
                cv_rows.append({"task": "curve", "input_set": input_set, "target": column, "model": model_name,
                                **metrics(train.loc[ok, column], values)})
    for observed, target in FORECAST_PAIRS:
        ok = train[size_column(target)].notna()
        actual = train.loc[ok, size_column(target)].to_numpy()
        start = train.loc[ok, size_column(observed)].to_numpy()
        gpr, linear = cv_out[f"forecast|{observed:g}->{target:g}"]
        gap = actual - start
        constant = np.empty(len(gap))
        for learn, valid in folds_for(len(gap)):
            constant[valid] = gap[learn].mean()
        for model_name, values in (("GPR", start + np.maximum(gpr, 0)), ("Linear Regression", start + linear),
                                   ("Constant gap", start + constant)):
            cv_rows.append({"task": "forecast", "input_set": FORECAST_INPUT_SET,
                            "target": f"{observed:g}%->{target:g}%", "model": model_name,
                            **metrics(actual, values)})
    cv_table = pd.DataFrame(cv_rows)
    cv_table.to_csv(REPORTS_DIR / "cv_results.csv", index=False)

    # 40 test run'ı.
    test_rows, predictions = [], {}
    for input_set in INPUT_SETS:
        predictions[input_set] = predict_curve(bundle, test, input_set)
        for column in CURVE_COLUMNS:
            ok = test[column].notna()
            test_rows.append({"task": "curve", "input_set": input_set, "target": column,
                              **metrics(test.loc[ok, column], predictions[input_set].loc[ok, column])})
    forecast_rows = []
    curve_geometry = predictions["geometry"]
    for observed, target in FORECAST_PAIRS:
        ok = test[size_column(target)].notna()
        sub = test.loc[ok]
        actual = sub[size_column(target)].to_numpy()
        forecast = predict_forecast(bundle, sub, observed, target)
        gap = (train[size_column(target)] - train[size_column(observed)]).mean()
        constant = sub[size_column(observed)].to_numpy() + gap
        curve_only = curve_geometry.loc[ok, size_column(target)].to_numpy()
        test_rows.append({"task": "forecast", "input_set": FORECAST_INPUT_SET,
                          "target": f"{observed:g}%->{target:g}%", **metrics(actual, forecast)})
        forecast_rows.append({"observed_pct": observed, "target_pct": target,
                              "test_mae_forecast": metrics(actual, forecast)["mae_log10N"],
                              "test_mae_curve_model": metrics(actual, curve_only)["mae_log10N"],
                              "test_mae_constant_gap": metrics(actual, constant)["mae_log10N"]})
    test_table = pd.DataFrame(test_rows)
    test_table.to_csv(REPORTS_DIR / "test_results.csv", index=False)
    forecast_table = pd.DataFrame(forecast_rows)
    forecast_table.to_csv(REPORTS_DIR / "forecast_comparison.csv", index=False)
    long = []
    for input_set, frame in predictions.items():
        for column in CURVE_COLUMNS:
            long.append(pd.DataFrame({"job": test["job"], "input_set": input_set, "target": column,
                                      "actual": test[column], "predicted": frame[column]}))
    pd.concat(long, ignore_index=True).to_csv(REPORTS_DIR / "test_predictions.csv", index=False)
    plot_curves(test, predictions["geometry"], REPORTS_DIR / "test_growth_curves.png")
    plot_forecast(forecast_table, REPORTS_DIR / "test_forecast_1pct.png")

    metadata = {
        "dataset_version": DATASET_VERSION, "input_sets": {k: list(v) for k, v in INPUT_SETS.items()},
        "curve_targets": list(CURVE_COLUMNS), "forecast_pairs": [f"{o:g}->{t:g}" for o, t in FORECAST_PAIRS],
        "forecast_input_set": FORECAST_INPUT_SET,
        "method": "StandardScaler + GPR Matérn 5/2 ARD + WhiteKernel; hedef log10 N; growth curve kümülatif "
                  "maksimumla artan yapılır; forecast hedefi log10 N aralığıdır (negatifse 0).",
        "split": "Sağlayıcının role sütunu: 150 train / 40 test. CV: 5 katlı, random_state=42, yalnızca train.",
        "excluded": "Job 183 1e7 cycle'da %1'e ulaşmadı; logN_1pct ve onu hedefleyen forecast'lerden çıkarıldı.",
        "n_train": int(len(train)), "n_test": int(len(test)),
        "learned_kernels": kernels,
        "runs_sha256": sha256(RUNS_FILE), "curves_sha256": sha256(CURVES_FILE), "model_sha256": sha256(MODEL_FILE),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__,
        "duration_s": round(time.perf_counter() - started, 1),
        "scope": "T300/BSL914C plain-weave hücre, x yönünde R = 0.1 sabit genlikli yük; hasar yalnızca weft "
                 "ipliklerinde matrix crack; %1 iplik hacmine kadar.",
        "limitations": "Etiketler sağlayıcının progressive damage simülasyonundan gelir; deney doğrulaması yok.",
    }
    METADATA_FILE.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    (REPORTS_DIR / "training_warnings.txt").write_text(
        "\n".join(warnings_log) if warnings_log else "Eğitim uyarısı yok.\n", encoding="utf-8")

    curve_rows = test_table.loc[test_table["task"] == "curve"].pivot(
        index="target", columns="input_set", values="mae_log10N").loc[list(CURVE_COLUMNS)]
    cv_gpr = cv_table.loc[(cv_table["task"] == "curve") & (cv_table["model"] == "GPR") &
                          (cv_table["input_set"] == "geometry")].set_index("target")["mae_log10N"]
    cv_lin = cv_table.loc[(cv_table["task"] == "curve") & (cv_table["model"] == "Linear Regression") &
                          (cv_table["input_set"] == "geometry")].set_index("target")["mae_log10N"]
    curve_rows.insert(0, "CV_linear_geometry", cv_lin)
    curve_rows.insert(0, "CV_GPR_geometry", cv_gpr)
    print("\nGrowth curve, MAE log10 N:")
    print(curve_rows.round(3).to_string())
    print("\nForecast, test MAE log10 N:")
    print(forecast_table.round(3).to_string(index=False))
    print(f"\nModel: {MODEL_FILE} ({MODEL_FILE.stat().st_size / 1e6:.1f} MB), süre {metadata['duration_s']:.0f} s")


if __name__ == "__main__":
    main()
