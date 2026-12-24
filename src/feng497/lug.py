"""Pim yüklü kompozit lug (makro + meso): veri yükleme, özellikler ve eğitim/test ayrımı.

Dataset (LugCrackGrowth_dataset): T300/914 düz örgü (plain-weave) 300 lug tasarımı.
Her tasarım için:
  - makro lug statik FE analizi ve ilk iplik çatlağı (statik, 1e3, 1e6 çevrim),
  - kritik noktadaki 4 x 4 mm ortalama gerinimlerle yüklenen örgü birim hücresinde
    yorulma çatlak büyümesi (%2 iplik hacmine veya 1e7 çevrime kadar, R = 0.1).

Not: Veri seti makro (lug) ve meso (örgü hücre) ölçeklerini birleştirir; ayrı bir
mikro ölçek (lif–reçine arayüzü) simülasyonu içermez (iplik özellikleri analitik
olarak vf = 0.744 ile homojenleştirilmiştir).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from .paths import PROJECT_ROOT

DATASET_VERSION = "lug_crack_growth_v1"
DATA_DIR = PROJECT_ROOT / "data" / "raw" / DATASET_VERSION
RESULTS_FILE = DATA_DIR / "results.csv"
CURVES_FILE = DATA_DIR / "growth_curves.csv"
SPLIT_FILE = DATA_DIR / "split.csv"
NPZ_NAME = "crack_growth.npz"
MODELS_DIR = PROJECT_ROOT / "models" / "lug_v1"
REPORTS_DIR = PROJECT_ROOT / "reports" / "lug_v1"

SPLIT_SEED = 42
TEST_SIZE = 60  # 240 eğitim / 60 ayrılmış test

PLY_THICKNESS_MM = 0.239
GEOMETRY_COLUMNS = ("D_mm", "W_over_D", "e_over_D", "n_plies", "frac_45")
INPUT_BOUNDS = {
    "D_mm": (6.0, 14.0),
    "W_over_D": (2.0, 4.5),
    "e_over_D": (1.5, 4.0),
    "n_plies": (8.0, 16.0),
    "frac_45": (0.0, 0.75),
    "growth_F_max_N": (700.0, 5200.0),
    "growth_load_ratio": (0.62, 0.92),
}

FIRST_CRACK_TARGETS = (
    "F_first_crack_N_static",
    "F_first_crack_N_1e3",
    "F_first_crack_N_1e6",
)
CRACK_SIZES_PCT = (0.25, 0.5, 1.0, 1.5, 2.0)


def growth_logn_col(size):
    return f"growth_logN_{size:g}"


def growth_e_col(size):
    return f"growth_E_{size:g}"


GROWTH_CURVE_COLUMNS = (
    "growth_first_crack_logN",
    *(growth_logn_col(s) for s in CRACK_SIZES_PCT),
)
STIFFNESS_COLUMNS = tuple(growth_e_col(s) for s in CRACK_SIZES_PCT)

# Girdi setleri:
# - design: sadece lug geometrisi ve layup özeti (FE gerekmez)
# - geometry_load: design + maksimum çevrimsel pim kuvveti (FE gerekmez)
# - geometry_ratio: design + statik %1 yük oranı (tek statik FE çözümü gerekir)
DESIGN_FEATURES = ("D_mm", "W_over_D", "e_over_D", "n_plies", "frac_45", "W_mm", "e_mm", "thickness_mm")
GROWTH_INPUT_SETS = {
    "geometry_load": (*DESIGN_FEATURES, "growth_F_max_N", "load_per_Dt"),
    "geometry_ratio": (*DESIGN_FEATURES, "growth_load_ratio"),
}


def load_results(path=RESULTS_FILE):
    df = pd.read_csv(path)
    required = {
        "case_id",
        *GEOMETRY_COLUMNS,
        "layup",
        "W_mm",
        "e_mm",
        "thickness_mm",
        *FIRST_CRACK_TARGETS,
        "driver_static",
        "driver_1e3",
        "driver_1e6",
        "growth_load_ratio",
        "growth_F_max_N",
        *GROWTH_CURVE_COLUMNS,
        *STIFFNESS_COLUMNS,
        "growth_cracked_end",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"results.csv eksik sütunlar: {sorted(missing)}")
    if df["case_id"].duplicated().any():
        raise ValueError("results.csv içinde yinelenen case_id var.")
    return df.sort_values("case_id").reset_index(drop=True)


def make_split(df, seed=SPLIT_SEED, test_size=TEST_SIZE):
    """driver_static x n_plies üzerinde katmanlı 240/60 eğitim-test ayrımı."""
    strata = df["driver_static"].astype(str) + "_" + df["n_plies"].astype(str)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, strata))
    roles = np.full(len(df), "train", dtype=object)
    roles[test_idx] = "test"
    return pd.DataFrame({"case_id": df["case_id"].to_numpy(dtype=int), "role": roles})


def load_split(df=None, create=False):
    if SPLIT_FILE.is_file():
        split = pd.read_csv(SPLIT_FILE)
        if set(split["role"]) != {"train", "test"}:
            raise ValueError("split.csv role sütunu train/test olmalı.")
    elif create:
        if df is None:
            df = load_results()
        split = make_split(df)
        split.to_csv(SPLIT_FILE, index=False)
    else:
        raise ValueError(f"{SPLIT_FILE} bulunamadı. Önce `python -m feng497 inspect-lug` çalıştırın.")
    if df is None:
        df = load_results()
    merged = df.merge(split, on="case_id", validate="one_to_one")
    if len(merged) != len(df):
        raise ValueError("split.csv ile results.csv case_id eşleşmesi eksik.")
    return merged


def regime_mask(frame):
    """Fiziksel rejim: frac_45 == 0 (tamamı 0° -> shear), frac_45 > 0 (transverse)."""
    return (frame["frac_45"].to_numpy(dtype=float) == 0.0)


def validate_design_inputs(frame, check_columns=GEOMETRY_COLUMNS):
    missing = set(check_columns).difference(frame.columns)
    if missing:
        raise ValueError(f"Eksik girdi sütunları: {sorted(missing)}")
    values = frame[list(check_columns)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Girdi değerleri sonlu sayılar olmalı.")
    for col in check_columns:
        low, high = INPUT_BOUNDS[col]
        if not frame[col].between(low, high).all():
            raise ValueError(f"{col} eğitim aralığı dışında: [{low:g}, {high:g}].")


def add_derived_design_columns(frame):
    out = frame.copy()
    if "W_mm" not in out.columns:
        out["W_mm"] = out["D_mm"] * out["W_over_D"]
    if "e_mm" not in out.columns:
        out["e_mm"] = out["D_mm"] * out["e_over_D"]
    if "thickness_mm" not in out.columns:
        out["thickness_mm"] = out["n_plies"] * PLY_THICKNESS_MM
    return out


def make_design_features(frame):
    validate_design_inputs(frame, GEOMETRY_COLUMNS)
    df = add_derived_design_columns(frame)
    return df[list(DESIGN_FEATURES)].astype(float).copy()


def make_growth_features(frame, input_set):
    if input_set not in GROWTH_INPUT_SETS:
        raise ValueError(f"Bilinmeyen input seti: {input_set}")
    if input_set == "geometry_load":
        validate_design_inputs(frame, (*GEOMETRY_COLUMNS, "growth_F_max_N"))
        df = add_derived_design_columns(frame)
        df["load_per_Dt"] = df["growth_F_max_N"] / (df["D_mm"] * df["thickness_mm"])
    else:
        validate_design_inputs(frame, (*GEOMETRY_COLUMNS, "growth_load_ratio"))
        df = add_derived_design_columns(frame)
    return df[list(GROWTH_INPUT_SETS[input_set])].astype(float).copy()


def load_npz(data_path):
    """crack_growth.npz dosyasını bir klasör veya doğrudan dosya yolundan yükle."""
    path = Path(data_path).expanduser()
    if path.is_dir():
        path = path / NPZ_NAME
    if not path.is_file():
        raise ValueError(f"{path} bulunamadı. --data-dir, {NPZ_NAME} dosyasını içeren klasör veya dosya yolu olmalı.")
    return np.load(path)


def check_regime_consistency(df):
    shear_mask = df["frac_45"] == 0.0
    mismatch = ((df["driver_static"] == "shear") != shear_mask).sum()
    if mismatch:
        raise ValueError(f"frac_45 == 0 ile driver_static == 'shear' uyuşmayan {mismatch} satır var.")


def main():
    df = load_results()
    check_regime_consistency(df)
    merged = load_split(df, create=True)
    print(f"Veri seti: {DATASET_VERSION} ({len(merged)} lug tasarımı)")
    print(f"Eğitim/test ayrımı ({SPLIT_FILE}):")
    print(merged.groupby(["role", "driver_static"]).size().unstack(fill_value=0).to_string())
    censored = merged["growth_logN_2"].isna()
    print(f"\nSansürlü koşular (1e7 çevrime %2'den önce ulaşan): {int(censored.sum())}")
    if censored.any():
        print(merged.loc[censored, ["case_id", "role", "driver_static", "growth_load_ratio", "growth_cracked_end"]].to_string(index=False))
    print("\nİlk çatlak yükleri [N] (tüm tasarımlar):")
    print(merged[list(FIRST_CRACK_TARGETS)].describe().loc[["min", "mean", "max"]].round(1).to_string())
    print("\nÇatlak büyüme noktaları [log10 N]:")
    print(merged[list(GROWTH_CURVE_COLUMNS)].describe().loc[["count", "min", "mean", "max"]].round(3).to_string())
    print("\n%2 çatlak boyutunda rijitlik oranı (growth_E_2) rejime göre:")
    print(merged.groupby("driver_static")["growth_E_2"].agg(["count", "min", "mean", "max"]).round(4).to_string())
    print("\n1e6 çevrimde mod değiştiren tasarımlar (transverse -> shear): "
          f"{int(((merged['driver_static'] == 'transverse') & (merged['driver_1e6'] == 'shear')).sum())}")
    print(f"4 mm'den dar yan kenar bayrağı (flag_side_lt_4mm == 1): {int((merged['flag_side_lt_4mm'] == 1).sum())}")
    print(f"Tüm katman dizilimleri simetrik mi: {all(s.split('/') == s.split('/')[::-1] for s in merged['layup'])}")


if __name__ == "__main__":
    main()
