"""Lug ilk çatlak, çatlak büyüme eğrisi, rijitlik düşüşü ve forecast modelleri.

Model seçimi yalnızca 240 eğitim lug tasarımında 5 katlı katmanlı CV ile yapılır;
60 ayrılmış test tasarımı en sonda bir kez değerlendirilir.

İncelenen ana keşif:
  - frac_45 == 0 (tamamı 0°): tüm tasarımlarda shear modu, %2 çatlakta ~%5.6 rijitlik kaybı.
  - frac_45 > 0: tüm tasarımlarda transverse modu, %2 çatlakta ~%0.3 rijitlik kaybı.
Bu yüzden rejim-ayrık (shear ve transverse için ayrı GPR) modeller, tek global GPR
ve doğrusal regresyon referansıyla CV'de karşılaştırılır.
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
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .lug import (
    CRACK_SIZES_PCT,
    CURVES_FILE,
    DATASET_VERSION,
    FIRST_CRACK_TARGETS,
    GROWTH_CURVE_COLUMNS,
    GROWTH_INPUT_SETS,
    MODELS_DIR,
    REPORTS_DIR,
    RESULTS_FILE,
    SPLIT_FILE,
    STIFFNESS_COLUMNS,
    growth_logn_col,
    load_split,
    make_design_features,
    make_growth_features,
    regime_mask,
)

MODEL_FILE = MODELS_DIR / "lug_models.joblib"
METADATA_FILE = MODELS_DIR / "model_info.json"
CV_SPLITS = 5
CV_SEED = 42
OBSERVED_SIZES_PCT = (0.25, 0.5, 1.0)
FORECAST_PAIRS = tuple(
    (obs, target) for obs in OBSERVED_SIZES_PCT for target in CRACK_SIZES_PCT if target > obs
)
FORECAST_INPUT_SET = "geometry_load"


def make_lug_gpr(n_features, *, log_target=False, white_bounds=(1e-6, 10.0)):
    kernel = (
        ConstantKernel(1.0) * Matern(length_scale=np.ones(n_features), nu=2.5)
        + WhiteKernel(1e-3, white_bounds)
    )
    reg = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=3,
            random_state=0,
        ),
    )
    if log_target:
        return TransformedTargetRegressor(regressor=reg, func=np.log, inverse_func=np.exp)
    return reg


def fit_quiet(model, X, y):
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted = clone(model).fit(X, y)
    return fitted, [f"{w.category.__name__}: {w.message}" for w in caught]


def fit_regime_gpr(X, y, is_shear, *, log_target=False, white_bounds=(1e-6, 10.0)):
    """shear (frac_45 == 0) ve transverse (frac_45 > 0) için ayrı GPR eğit."""
    models = {}
    msgs = []
    for name, mask in (("shear", is_shear), ("transverse", ~is_shear)):
        Xm = X.loc[mask]
        ym = y.loc[mask]
        # shear rejiminde frac_45 sabit 0 olduğu için varyanssız sütunları düş.
        keep_cols = [c for c in Xm.columns if Xm[c].nunique() > 1]
        fitted, caught = fit_quiet(
            make_lug_gpr(len(keep_cols), log_target=log_target, white_bounds=white_bounds),
            Xm[keep_cols],
            ym,
        )
        models[name] = {"model": fitted, "columns": keep_cols}
        msgs += [f"{name}: {m}" for m in caught]
    return models, msgs


def predict_regime(models, X, is_shear):
    out = np.empty(len(X), dtype=float)
    with threadpool_limits(limits=1):
        for name, mask in (("shear", is_shear), ("transverse", ~is_shear)):
            if np.any(mask):
                entry = models[name]
                out[mask] = entry["model"].predict(X.loc[mask, entry["columns"]])
    return out


def force_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    err = predicted - actual
    ape = 100.0 * np.abs(err) / actual
    return {
        "n": int(len(actual)),
        "mae": float(np.abs(err).mean()),
        "mape_pct": float(ape.mean()),
        "max_ape_pct": float(ape.max()),
        "max_abs_err": float(np.abs(err).max()),
    }


def logn_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    err = predicted - actual
    factor = 10.0 ** np.abs(err)
    return {
        "n": int(len(actual)),
        "mae_log10N": float(np.abs(err).mean()),
        "median_factor": float(np.median(factor)),
        "p90_factor": float(np.percentile(factor, 90)),
        "max_abs_err_log10N": float(np.abs(err).max()),
    }


def stiffness_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    err = predicted - actual
    return {
        "n": int(len(actual)),
        "mae_ratio": float(np.abs(err).mean()),
        "mae_pct_pts": float(100.0 * np.abs(err).mean()),
        "max_abs_err_pct_pts": float(100.0 * np.abs(err).max()),
    }


def monotone_curves(arr):
    return np.maximum.accumulate(np.asarray(arr, dtype=float), axis=1)


def non_increasing_stiffness(arr):
    return np.clip(np.minimum.accumulate(np.asarray(arr, dtype=float), axis=1), 0.0, 1.0)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_cv_folds(train_df):
    strata = train_df["driver_static"].astype(str) + "_" + train_df["n_plies"].astype(str)
    skf = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=CV_SEED)
    return list(skf.split(train_df, strata))


def eval_first_crack(train_df, test_df, folds, warnings_log):
    X_train = make_design_features(train_df)
    X_test = make_design_features(test_df)
    is_shear_tr = regime_mask(train_df)
    is_shear_te = regime_mask(test_df)

    cv_rows, test_rows = [], []
    final_models = {}
    pred_cols = {}
    for target in FIRST_CRACK_TARGETS:
        y_tr = train_df[target].astype(float)
        y_te = test_df[target].astype(float)
        oof_lin = np.empty(len(train_df))
        oof_global = np.empty(len(train_df))
        oof_regime = np.empty(len(train_df))
        for fnum, (li, vi) in enumerate(folds, 1):
            lin = LinearRegression().fit(X_train.iloc[li], np.log(y_tr.iloc[li]))
            oof_lin[vi] = np.exp(lin.predict(X_train.iloc[vi]))
            mg, w1 = fit_quiet(make_lug_gpr(X_train.shape[1], log_target=True, white_bounds=(1e-10, 1e-1)),
                               X_train.iloc[li], y_tr.iloc[li])
            oof_global[vi] = mg.predict(X_train.iloc[vi])
            mr, w2 = fit_regime_gpr(X_train.iloc[li], y_tr.iloc[li], is_shear_tr[li],
                                    log_target=True, white_bounds=(1e-10, 1e-1))
            oof_regime[vi] = predict_regime(mr, X_train.iloc[vi], is_shear_tr[vi])
            warnings_log += [f"{target} CV{fnum} global: {m}" for m in w1]
            warnings_log += [f"{target} CV{fnum} regime: {m}" for m in w2]
        for method, preds in (("linear_log", oof_lin), ("gpr_global_log", oof_global), ("gpr_regime_log", oof_regime)):
            m = force_metrics(y_tr, preds)
            cv_rows.append({"task": "first_crack", "input_set": "design", "target": target, "model": method,
                            "metric_main": m["mape_pct"], "metric_unit": "mape_pct", "mae": m["mae"],
                            "max_err": m["max_ape_pct"], "n": m["n"]})

        # CV'de daha iyi olan GPR'yi son model olarak seç (berabereyse rejim-ayrık).
        m_g = force_metrics(y_tr, oof_global)["mape_pct"]
        m_r = force_metrics(y_tr, oof_regime)["mape_pct"]
        chosen = "gpr_regime_log" if m_r <= m_g else "gpr_global_log"
        if chosen == "gpr_regime_log":
            fitted, wf = fit_regime_gpr(X_train, y_tr, is_shear_tr, log_target=True, white_bounds=(1e-10, 1e-1))
            test_pred = predict_regime(fitted, X_test, is_shear_te)
        else:
            fitted, wf = fit_quiet(make_lug_gpr(X_train.shape[1], log_target=True, white_bounds=(1e-10, 1e-1)),
                                   X_train, y_tr)
            test_pred = fitted.predict(X_test)
        warnings_log += [f"{target} final: {m}" for m in wf]
        final_models[target] = {"kind": chosen, "model": fitted}
        pred_cols[f"pred_{target}"] = test_pred

        for group, mask in (("all", np.ones(len(test_df), bool)), ("shear", is_shear_te), ("transverse", ~is_shear_te)):
            mt = force_metrics(y_te.iloc[np.flatnonzero(mask)], test_pred[mask])
            test_rows.append({"task": "first_crack", "input_set": "design", "target": target, "model": chosen,
                              "group": group, "n": mt["n"], "mae": mt["mae"], "metric_main": mt["mape_pct"],
                              "metric_unit": "mape_pct", "max_err": mt["max_ape_pct"]})

    return final_models, cv_rows, test_rows, pred_cols


def eval_growth_curves(train_df, test_df, folds, warnings_log):
    is_shear_tr = regime_mask(train_df)
    is_shear_te = regime_mask(test_df)
    cv_rows, test_rows = [], []
    final_models = {}
    pred_cols = {}

    for input_set in GROWTH_INPUT_SETS:
        X_tr = make_growth_features(train_df, input_set)
        X_te = make_growth_features(test_df, input_set)
        final_models[input_set] = {}
        oof_dict = {"linear": [], "gpr_global": [], "gpr_regime": []}
        test_raw = []
        chosen_map = {}

        for target in GROWTH_CURVE_COLUMNS:
            y_tr_all = train_df[target].astype(float)
            valid_tr = y_tr_all.notna().to_numpy()
            oof_lin = np.full(len(train_df), np.nan)
            oof_glob = np.full(len(train_df), np.nan)
            oof_reg = np.full(len(train_df), np.nan)
            for fnum, (li, vi) in enumerate(folds, 1):
                li_v = li[valid_tr[li]]
                vi_v = vi[valid_tr[vi]]
                if len(vi_v) == 0:
                    continue
                lin = LinearRegression().fit(X_tr.iloc[li_v], y_tr_all.iloc[li_v])
                oof_lin[vi_v] = lin.predict(X_tr.iloc[vi_v])
                mg, w1 = fit_quiet(make_lug_gpr(X_tr.shape[1]), X_tr.iloc[li_v], y_tr_all.iloc[li_v])
                oof_glob[vi_v] = mg.predict(X_tr.iloc[vi_v])
                mr, w2 = fit_regime_gpr(X_tr.iloc[li_v], y_tr_all.iloc[li_v], is_shear_tr[li_v])
                oof_reg[vi_v] = predict_regime(mr, X_tr.iloc[vi_v], is_shear_tr[vi_v])
                warnings_log += [f"{input_set}.{target} CV{fnum} global: {m}" for m in w1]
                warnings_log += [f"{input_set}.{target} CV{fnum} regime: {m}" for m in w2]

            for method, arr in (("linear", oof_lin), ("gpr_global", oof_glob), ("gpr_regime", oof_reg)):
                mt = logn_metrics(y_tr_all[valid_tr], arr[valid_tr])
                cv_rows.append({"task": "growth_curve", "input_set": input_set, "target": target, "model": method,
                                "metric_main": mt["mae_log10N"], "metric_unit": "mae_log10N",
                                "mae": mt["mae_log10N"], "max_err": mt["max_abs_err_log10N"], "n": mt["n"]})

            m_g = logn_metrics(y_tr_all[valid_tr], oof_glob[valid_tr])["mae_log10N"]
            m_r = logn_metrics(y_tr_all[valid_tr], oof_reg[valid_tr])["mae_log10N"]
            chosen = "gpr_regime" if m_r <= m_g else "gpr_global"
            chosen_map[target] = chosen
            if chosen == "gpr_regime":
                fitted, wf = fit_regime_gpr(X_tr.loc[valid_tr], y_tr_all.loc[valid_tr], is_shear_tr[valid_tr])
                tp = predict_regime(fitted, X_te, is_shear_te)
            else:
                fitted, wf = fit_quiet(make_lug_gpr(X_tr.shape[1]), X_tr.loc[valid_tr], y_tr_all.loc[valid_tr])
                tp = fitted.predict(X_te)
            warnings_log += [f"{input_set}.{target} final: {m}" for m in wf]
            final_models[input_set][target] = {"kind": chosen, "model": fitted}
            test_raw.append(tp)

        test_mono = monotone_curves(np.column_stack(test_raw))
        for j, target in enumerate(GROWTH_CURVE_COLUMNS):
            pred_cols[f"pred_{input_set}_{target}"] = test_mono[:, j]
            y_te_all = test_df[target].astype(float).to_numpy()
            valid_te = ~np.isnan(y_te_all)
            for group, mask in (
                ("all", valid_te),
                ("shear", valid_te & is_shear_te),
                ("transverse", valid_te & (~is_shear_te)),
            ):
                if not np.any(mask):
                    continue
                mt = logn_metrics(y_te_all[mask], test_mono[mask, j])
                test_rows.append({
                    "task": "growth_curve", "input_set": input_set, "target": target,
                    "model": chosen_map[target], "group": group, "n": mt["n"],
                    "mae": mt["mae_log10N"], "metric_main": mt["mae_log10N"],
                    "metric_unit": "mae_log10N", "median_factor": mt["median_factor"],
                    "p90_factor": mt["p90_factor"], "max_err": mt["max_abs_err_log10N"],
                })

    return final_models, cv_rows, test_rows, pred_cols


def eval_stiffness(train_df, test_df, folds, warnings_log):
    is_shear_tr = regime_mask(train_df)
    is_shear_te = regime_mask(test_df)
    X_tr = make_growth_features(train_df, "geometry_ratio")
    X_te = make_growth_features(test_df, "geometry_ratio")

    cv_rows, test_rows = [], []
    final_models = {}
    pred_cols = {}
    raw_test = []
    chosen_map = {}

    for target in STIFFNESS_COLUMNS:
        y_tr_all = train_df[target].astype(float)
        valid_tr = y_tr_all.notna().to_numpy()
        oof_glob = np.full(len(train_df), np.nan)
        oof_reg = np.full(len(train_df), np.nan)
        for fnum, (li, vi) in enumerate(folds, 1):
            li_v = li[valid_tr[li]]
            vi_v = vi[valid_tr[vi]]
            if len(vi_v) == 0:
                continue
            mg, w1 = fit_quiet(make_lug_gpr(X_tr.shape[1], white_bounds=(1e-8, 1.0)),
                               X_tr.iloc[li_v], y_tr_all.iloc[li_v])
            oof_glob[vi_v] = mg.predict(X_tr.iloc[vi_v])
            mr, w2 = fit_regime_gpr(X_tr.iloc[li_v], y_tr_all.iloc[li_v], is_shear_tr[li_v],
                                    white_bounds=(1e-8, 1.0))
            oof_reg[vi_v] = predict_regime(mr, X_tr.iloc[vi_v], is_shear_tr[vi_v])
            warnings_log += [f"stiffness.{target} CV{fnum} global: {m}" for m in w1]
            warnings_log += [f"stiffness.{target} CV{fnum} regime: {m}" for m in w2]

        for method, arr in (("gpr_global", oof_glob), ("gpr_regime", oof_reg)):
            mt = stiffness_metrics(y_tr_all[valid_tr], arr[valid_tr])
            cv_rows.append({"task": "stiffness", "input_set": "geometry_ratio", "target": target, "model": method,
                            "metric_main": mt["mae_pct_pts"], "metric_unit": "mae_pct_pts",
                            "mae": mt["mae_ratio"], "max_err": mt["max_abs_err_pct_pts"], "n": mt["n"]})

        m_g = stiffness_metrics(y_tr_all[valid_tr], oof_glob[valid_tr])["mae_pct_pts"]
        m_r = stiffness_metrics(y_tr_all[valid_tr], oof_reg[valid_tr])["mae_pct_pts"]
        chosen = "gpr_regime" if m_r <= m_g else "gpr_global"
        chosen_map[target] = chosen
        if chosen == "gpr_regime":
            fitted, wf = fit_regime_gpr(X_tr.loc[valid_tr], y_tr_all.loc[valid_tr], is_shear_tr[valid_tr],
                                        white_bounds=(1e-8, 1.0))
            tp = predict_regime(fitted, X_te, is_shear_te)
        else:
            fitted, wf = fit_quiet(make_lug_gpr(X_tr.shape[1], white_bounds=(1e-8, 1.0)),
                                   X_tr.loc[valid_tr], y_tr_all.loc[valid_tr])
            tp = fitted.predict(X_te)
        warnings_log += [f"stiffness.{target} final: {m}" for m in wf]
        final_models[target] = {"kind": chosen, "model": fitted}
        raw_test.append(tp)

    test_mono = non_increasing_stiffness(np.column_stack(raw_test))
    for j, target in enumerate(STIFFNESS_COLUMNS):
        pred_cols[f"pred_{target}"] = test_mono[:, j]
        y_te_all = test_df[target].astype(float).to_numpy()
        valid_te = ~np.isnan(y_te_all)
        for group, mask in (
            ("all", valid_te),
            ("shear", valid_te & is_shear_te),
            ("transverse", valid_te & (~is_shear_te)),
        ):
            if not np.any(mask):
                continue
            mt = stiffness_metrics(y_te_all[mask], test_mono[mask, j])
            test_rows.append({
                "task": "stiffness", "input_set": "geometry_ratio", "target": target,
                "model": chosen_map[target], "group": group, "n": mt["n"],
                "mae": mt["mae_ratio"], "metric_main": mt["mae_pct_pts"],
                "metric_unit": "mae_pct_pts", "max_err": mt["max_abs_err_pct_pts"],
            })

    return final_models, cv_rows, test_rows, pred_cols


def eval_forecast(train_df, test_df, growth_models, folds, warnings_log):
    is_shear_tr = regime_mask(train_df)
    is_shear_te = regime_mask(test_df)
    cv_rows, test_rows = [], []
    final_models = {}

    for obs, target in FORECAST_PAIRS:
        obs_col, tgt_col = growth_logn_col(obs), growth_logn_col(target)
        valid_tr = train_df[obs_col].notna() & train_df[tgt_col].notna()
        valid_te = test_df[obs_col].notna() & test_df[tgt_col].notna()
        tr = train_df.loc[valid_tr].reset_index(drop=True)
        te = test_df.loc[valid_te].reset_index(drop=True)
        sh_tr, sh_te = is_shear_tr[valid_tr], is_shear_te[valid_te]

        X_tr = make_growth_features(tr, FORECAST_INPUT_SET)
        X_tr["logN_observed"] = tr[obs_col].astype(float)
        X_te = make_growth_features(te, FORECAST_INPUT_SET)
        X_te["logN_observed"] = te[obs_col].astype(float)
        gap_tr = (tr[tgt_col] - tr[obs_col]).astype(float)
        y_tr_abs = tr[tgt_col].astype(float).to_numpy()
        y_te_abs = te[tgt_col].astype(float).to_numpy()

        pair_folds = list(
            StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=CV_SEED).split(
                tr, tr["driver_static"].astype(str)
            )
        )
        oof_gap = np.empty(len(tr))
        oof_const = np.empty(len(tr))
        for fnum, (li, vi) in enumerate(pair_folds, 1):
            oof_const[vi] = tr[obs_col].iloc[vi].to_numpy() + gap_tr.iloc[li].mean()
            mr, w2 = fit_regime_gpr(X_tr.iloc[li], gap_tr.iloc[li], sh_tr[li])
            oof_gap[vi] = tr[obs_col].iloc[vi].to_numpy() + predict_regime(mr, X_tr.iloc[vi], sh_tr[vi])
            warnings_log += [f"forecast_{obs:g}_{target:g} CV{fnum}: {m}" for m in w2]

        for method, arr in (("constant_gap", oof_const), ("gpr_regime_gap", oof_gap)):
            mt = logn_metrics(y_tr_abs, arr)
            cv_rows.append({"observed_pct": obs, "target_pct": target, "model": method, **mt})

        fitted, wf = fit_regime_gpr(X_tr, gap_tr, sh_tr)
        warnings_log += [f"forecast_{obs:g}_{target:g} final: {m}" for m in wf]
        final_models[f"{obs:g}->{target:g}"] = {"kind": "gpr_regime", "model": fitted}

        pred_abs = te[obs_col].to_numpy(dtype=float) + np.maximum(0.0, predict_regime(fitted, X_te, sh_te))
        pred_const = te[obs_col].to_numpy(dtype=float) + gap_tr.mean()
        # Gözlemsiz growth curve kıyaslaması
        gc_entry = growth_models[FORECAST_INPUT_SET][tgt_col]
        X_te_noobs = make_growth_features(te, FORECAST_INPUT_SET)
        if gc_entry["kind"] == "gpr_regime":
            pred_noobs = predict_regime(gc_entry["model"], X_te_noobs, sh_te)
        else:
            pred_noobs = gc_entry["model"].predict(X_te_noobs)

        for method, arr in (("constant_gap", pred_const), ("growth_curve_no_obs", pred_noobs), ("forecast_gpr", pred_abs)):
            mt = logn_metrics(y_te_abs, arr)
            test_rows.append({"observed_pct": obs, "target_pct": target, "model": method, **mt})

    return final_models, cv_rows, test_rows


def predict_first_crack(bundle, frame):
    X = make_design_features(frame)
    is_shear = regime_mask(frame)
    out = {}
    for target in FIRST_CRACK_TARGETS:
        entry = bundle["first_crack"][target]
        if entry["kind"] == "gpr_regime_log":
            out[target] = predict_regime(entry["model"], X, is_shear)
        else:
            with threadpool_limits(limits=1):
                out[target] = entry["model"].predict(X)
    return pd.DataFrame(out, index=frame.index)


def predict_growth_curve(bundle, frame, input_set):
    X = make_growth_features(frame, input_set)
    is_shear = regime_mask(frame)
    cols = []
    for target in GROWTH_CURVE_COLUMNS:
        entry = bundle["growth_curve"][input_set][target]
        if entry["kind"] == "gpr_regime":
            cols.append(predict_regime(entry["model"], X, is_shear))
        else:
            with threadpool_limits(limits=1):
                cols.append(entry["model"].predict(X))
    return pd.DataFrame(monotone_curves(np.column_stack(cols)), columns=list(GROWTH_CURVE_COLUMNS), index=frame.index)


def predict_stiffness(bundle, frame):
    X = make_growth_features(frame, "geometry_ratio")
    is_shear = regime_mask(frame)
    cols = []
    for target in STIFFNESS_COLUMNS:
        entry = bundle["stiffness"][target]
        if entry["kind"] == "gpr_regime":
            cols.append(predict_regime(entry["model"], X, is_shear))
        else:
            with threadpool_limits(limits=1):
                cols.append(entry["model"].predict(X))
    return pd.DataFrame(non_increasing_stiffness(np.column_stack(cols)), columns=list(STIFFNESS_COLUMNS), index=frame.index)


def predict_forecast(bundle, frame, observed_size, target_size):
    key = f"{observed_size:g}->{target_size:g}"
    if key not in bundle["forecast"]:
        raise ValueError(f"Desteklenmeyen forecast çifti: {key}")
    X = make_growth_features(frame, FORECAST_INPUT_SET)
    obs_col = growth_logn_col(observed_size)
    X["logN_observed"] = frame[obs_col].to_numpy(dtype=float)
    is_shear = regime_mask(frame)
    gap = np.maximum(0.0, predict_regime(bundle["forecast"][key]["model"], X, is_shear))
    return frame[obs_col].to_numpy(dtype=float) + gap


def plot_overview(df, out_dir):
    curves = pd.read_csv(CURVES_FILE)
    meta = df[["case_id", "driver_static", "growth_load_ratio"]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, regime, title in zip(axes, ("transverse", "shear"), ("Transverse regime (frac_45 > 0, n=225)", "Shear regime (frac_45 = 0, n=75)")):
        sub_ids = meta.loc[meta["driver_static"] == regime]
        cmap = plt.get_cmap("viridis")
        norm = plt.Normalize(0.62, 0.92)
        for _, row in sub_ids.iterrows():
            c = curves.loc[curves["case_id"] == row["case_id"]]
            ax.plot(np.log10(c["N"]), 100.0 * c["cracked_yarn_fraction"], color=cmap(norm(row["growth_load_ratio"])),
                    alpha=0.35, lw=0.9)
        ax.set(title=title, xlabel="log10(N)", ylabel="Cracked yarn volume [%]", ylim=(0, 2.08), xlim=(0, 7.1))
        ax.grid(alpha=0.25)
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0.62, 0.92))
    fig.colorbar(sm, ax=axes, label="growth_load_ratio (F_max / F_static_1%)")
    fig.suptitle("LugCrackGrowth: all 300 fatigue crack growth curves")
    fig.savefig(out_dir / "growth_curves_overview.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_parities(test_df, pred_df, out_dir):
    is_shear = regime_mask(test_df)

    # 1. First crack parity
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, target in zip(axes, FIRST_CRACK_TARGETS):
        y = test_df[target].to_numpy(dtype=float)
        p = pred_df[f"pred_{target}"].to_numpy(dtype=float)
        ax.scatter(y[~is_shear], p[~is_shear], s=26, alpha=0.85, label="transverse")
        ax.scatter(y[is_shear], p[is_shear], s=26, alpha=0.85, marker="^", label="shear (frac_45=0)")
        lo, hi = min(y.min(), p.min()) * 0.95, max(y.max(), p.max()) * 1.05
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        mape = 100.0 * np.abs((p - y) / y).mean()
        ax.set(title=f"{target}\nMAPE = {mape:.2f}%", xlabel="FE [N]", ylabel="ML [N]")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.suptitle("Held-out test (60 lugs): first yarn crack pin force")
    fig.tight_layout()
    fig.savefig(out_dir / "first_crack_parity.png", dpi=140)
    plt.close(fig)

    # 2. Crack growth parity (%1 and %2 for both input sets)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, target in zip(axes, ("growth_logN_1", "growth_logN_2")):
        y = test_df[target].to_numpy(dtype=float)
        valid = ~np.isnan(y)
        for input_set, marker in (("geometry_load", "o"), ("geometry_ratio", "x")):
            p = pred_df[f"pred_{input_set}_{target}"].to_numpy(dtype=float)
            mae = np.abs(p[valid] - y[valid]).mean()
            ax.scatter(y[valid], p[valid], s=28, alpha=0.8, marker=marker, label=f"{input_set} (MAE={mae:.3f})")
        lo, hi = y[valid].min() - 0.15, y[valid].max() + 0.15
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set(title=target, xlabel="FE log10(N)", ylabel="ML log10(N)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.suptitle("Held-out test (60 lugs): crack growth cycles")
    fig.tight_layout()
    fig.savefig(out_dir / "growth_parity.png", dpi=140)
    plt.close(fig)

    # 3. Stiffness retention at 2% cracked yarn volume
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    y = test_df["growth_E_2"].to_numpy(dtype=float)
    p = pred_df["pred_growth_E_2"].to_numpy(dtype=float)
    valid = ~np.isnan(y)
    ax.scatter(y[valid & ~is_shear], p[valid & ~is_shear], s=30, alpha=0.85, label="transverse")
    ax.scatter(y[valid & is_shear], p[valid & is_shear], s=30, alpha=0.85, marker="^", label="shear (frac_45=0)")
    ax.plot([0.938, 1.002], [0.938, 1.002], "k--", lw=1)
    mae_pp = 100.0 * np.abs(p[valid] - y[valid]).mean()
    ax.set(title=f"Stiffness ratio at 2% cracked yarn volume (MAE = {mae_pp:.3f} %pt)",
           xlabel="FE E / E0", ylabel="ML E / E0")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "stiffness_parity.png", dpi=140)
    plt.close(fig)


def main():
    started = time.perf_counter()
    df = load_split(create=True)
    train_df = df.loc[df["role"] == "train"].reset_index(drop=True)
    test_df = df.loc[df["role"] == "test"].reset_index(drop=True)
    folds = make_cv_folds(train_df)
    warnings_log = []

    print(f"Eğitim: {len(train_df)} lug, ayrılmış test: {len(test_df)} lug (5 katlı katmanlı CV).", flush=True)
    fc_models, fc_cv, fc_test, fc_preds = eval_first_crack(train_df, test_df, folds, warnings_log)
    print("İlk çatlak modelleri tamamlandı.", flush=True)
    gc_models, gc_cv, gc_test, gc_preds = eval_growth_curves(train_df, test_df, folds, warnings_log)
    print("Çatlak büyüme modelleri tamamlandı.", flush=True)
    st_models, st_cv, st_test, st_preds = eval_stiffness(train_df, test_df, folds, warnings_log)
    print("Rijitlik düşüşü modelleri tamamlandı.", flush=True)
    fr_models, fr_cv, fr_test = eval_forecast(train_df, test_df, gc_models, folds, warnings_log)
    print("Forecast modelleri tamamlandı.", flush=True)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    bundle = {
        "dataset_version": DATASET_VERSION,
        "first_crack": fc_models,
        "growth_curve": gc_models,
        "stiffness": st_models,
        "forecast": fr_models,
    }
    joblib.dump(bundle, MODEL_FILE, compress=3)

    cv_df = pd.DataFrame(fc_cv + gc_cv + st_cv)
    test_df_res = pd.DataFrame(fc_test + gc_test + st_test)
    pred_df = pd.DataFrame({"case_id": test_df["case_id"], "driver_static": test_df["driver_static"],
                            **{c: test_df[c] for c in (*FIRST_CRACK_TARGETS, *GROWTH_CURVE_COLUMNS, *STIFFNESS_COLUMNS)},
                            **fc_preds, **gc_preds, **st_preds})

    cv_df.to_csv(REPORTS_DIR / "cv_results.csv", index=False)
    test_df_res.to_csv(REPORTS_DIR / "test_results.csv", index=False)
    pred_df.to_csv(REPORTS_DIR / "test_predictions.csv", index=False)
    pd.DataFrame(fr_cv).to_csv(REPORTS_DIR / "forecast_cv_results.csv", index=False)
    pd.DataFrame(fr_test).to_csv(REPORTS_DIR / "forecast_test_results.csv", index=False)
    (REPORTS_DIR / "training_warnings.txt").write_text("\n".join(warnings_log) + ("\n" if warnings_log else ""),
                                                       encoding="utf-8")

    plot_overview(df, REPORTS_DIR)
    plot_parities(test_df, pred_df, REPORTS_DIR)

    meta = {
        "dataset_version": DATASET_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "duration_s": round(time.perf_counter() - started, 2),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "train_case_ids": train_df["case_id"].astype(int).tolist(),
        "test_case_ids": test_df["case_id"].astype(int).tolist(),
        "results_sha256": sha256(RESULTS_FILE),
        "split_sha256": sha256(SPLIT_FILE),
        "model_sha256": sha256(MODEL_FILE),
        "n_warnings": len(warnings_log),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "sklearn": sklearn.__version__},
        "scope_note": (
            "Makro (lug) + meso (plain-weave birim hücre). Ayrı mikro (lif–reçine arayüzü) "
            "simülasyonu içermez. R = 0.1 sabit genlik, %2 iplik hacmine veya 1e7 çevrime kadar."
        ),
    }
    METADATA_FILE.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== Test Özeti (group = all) ===")
    print(test_df_res.loc[test_df_res["group"] == "all", ["task", "input_set", "target", "model", "metric_main", "metric_unit"]]
          .to_string(index=False))
    print("\n=== Forecast Test (target = %2) ===")
    fr_t = pd.DataFrame(fr_test)
    print(fr_t.loc[fr_t["target_pct"] == 2.0, ["observed_pct", "model", "mae_log10N", "median_factor", "n"]]
          .to_string(index=False))
    print(f"\nKaydedildi: {MODEL_FILE} ({meta['duration_s']:.1f} s, {len(warnings_log)} uyarı)")


if __name__ == "__main__":
    main()
