"""Örgü hücresinde fatigue crack propagation: veri, fizik baseline'ı ve büyüme eğrileri.

Dataset (woven_crack_dataset_v1): 190 progressive fatigue simülasyonu. Her run bir
plain-weave hücresinin (4 x 4 mm, 12 x 48 x 48 eleman) x yönünde R = 0.1 cyclic
yük altında, iplik hacminin %1'i çatlayana kadar her elementin hangi cycle'da
çatladığını verir. Train/test ayrımı veri sağlayıcısından hazır gelir (150 / 40).

Bu modülde:
- runs.csv ve .npz okuma,
- hasarsız stress'ten her elementin crack initiation ömrü (sağlayıcının S–N ve
  Hashin–Rotem kurallarıyla; ilk çatlak cycle'ını birebir verir),
- her run için crack growth curve: belirli crack boyutlarına ulaşılan log10 N.
"""

import numpy as np
import pandas as pd

from .paths import PROJECT_ROOT
from .woven_field import rotation_matrices, to_tensor

DATASET_VERSION = "woven_crack_dataset_v1"
DATA_DIR = PROJECT_ROOT / "data" / "raw" / DATASET_VERSION
RUNS_FILE = DATA_DIR / "runs.csv"
CURVES_FILE = DATA_DIR / "growth_curves.csv"
NPZ_NAME = "woven_crack_dataset.npz"
MODELS_DIR = PROJECT_ROOT / "models" / "crack_v1"
REPORTS_DIR = PROJECT_ROOT / "reports" / "crack_v1"

GEOMETRY_COLUMNS = ("w_over_s", "T_mm", "tm_mm", "power")
LOAD_COLUMN = "Smax_MPa"
RATIO_COLUMN = "ratio"
# İki input seti: sadece geometri + yük, ya da bir statik FE çözümünden gelen yük oranı da.
INPUT_SETS = {
    "geometry": (*GEOMETRY_COLUMNS, LOAD_COLUMN),
    "geometry_ratio": (*GEOMETRY_COLUMNS, LOAD_COLUMN, RATIO_COLUMN),
}
INPUT_BOUNDS = {
    "w_over_s": (0.85, 0.99), "T_mm": (0.21, 0.28), "tm_mm": (0.008, 0.020), "power": (0.4, 1.0),
    "Smax_MPa": (70.0, 116.0), "ratio": (0.62, 0.92),
}
# Crack boyutu = çatlamış iplik hacmi yüzdesi. "first" = ilk çatlayan element.
CRACK_SIZES_PCT = (0.1, 0.25, 0.5, 0.75, 1.0)
CURVE_COLUMNS = ("logN_first", *(f"logN_{s:g}pct" for s in CRACK_SIZES_PCT))
GRID = (12, 48, 48)
CELL_MM = 4.0
AVERAGING_RADIUS_MM = 0.125
WARP, WEFT, RESIN = 2, 3, 0

# Sağlayıcının S–N tablosu (MATERIAL_AND_MODEL.txt bölüm 4): log10 N, XT, XC, YT, YC, S [MPa].
SN_TABLE = np.array([
    [0, 1500.00, 900.00, 27.00, 200.00, 80.00],
    [1, 1414.62, 845.10, 26.99, 167.37, 79.98],
    [2, 1365.49, 806.13, 24.72, 155.17, 75.12],
    [3, 1318.62, 769.52, 22.59, 143.11, 66.01],
    [4, 1273.73, 735.03, 20.62, 131.15, 57.51],
    [5, 1230.58, 702.46, 18.79, 119.26, 49.74],
    [6, 1188.97, 671.62, 17.11, 107.44, 42.73],
    [7, 1148.74, 642.39, 15.55, 95.75, 36.51],
    [8, 1109.74, 614.61, 14.11, 84.31, 31.03],
    [9, 1071.86, 588.18, 12.79, 73.31, 26.27],
])
LOG_N_GRID = np.round(np.arange(0.0, 9.0001, 0.01), 2)
NO_FAILURE_LOG_N = 9.5  # 1e9 cycle'a kadar çatlamayan elementler için kullanılan tavan


def load_runs(path=RUNS_FILE):
    runs = pd.read_csv(path)
    expected = {"job", "role", *GEOMETRY_COLUMNS, LOAD_COLUMN, RATIO_COLUMN, "first_crack_logN"}
    missing = expected.difference(runs.columns)
    if missing:
        raise ValueError(f"runs.csv eksik sütunlar: {sorted(missing)}")
    if set(runs["role"]) != {"train", "test"}:
        raise ValueError("runs.csv role sütunu train/test olmalı.")
    return runs


def validate_inputs(frame, columns):
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"Eksik input sütunları: {sorted(missing)}")
    values = frame[list(columns)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Input değerleri sonlu sayılar olmalı.")
    for column in columns:
        low, high = INPUT_BOUNDS[column]
        if not frame[column].between(low, high).all():
            raise ValueError(f"{column} eğitim aralığı dışında: [{low:g}, {high:g}].")


def make_features(frame, input_set):
    columns = INPUT_SETS[input_set]
    validate_inputs(frame, columns)
    return frame[list(columns)].astype(float).copy()


def load_npz(data_dir):
    """Sağlayıcının .npz dosyasını aç; satır sırası runs.csv ile aynıdır."""
    from pathlib import Path

    path = Path(data_dir).expanduser()
    path = path / NPZ_NAME if path.is_dir() else path
    if not path.is_file():
        raise ValueError(f"{path} bulunamadı. --data-dir, {NPZ_NAME} dosyasını içeren klasör olmalı.")
    return np.load(path)


def growth_curve(crack_log_n, family, volume):
    """Bir run için log10 N: ilk çatlak ve her crack boyutuna (%) ulaşılan an.

    Crack boyutu = çatlamış elementlerin hacmi / toplam iplik hacmi. Ulaşılmayan
    boyut NaN döner (ör. 1e7 cycle'da durmuş run).
    """
    cracked = ~np.isnan(crack_log_n)
    yarn_volume = volume[family != RESIN].sum()
    times = crack_log_n[cracked]
    order = np.argsort(times, kind="stable")
    cumulative = 100.0 * np.cumsum(volume[cracked][order]) / yarn_volume
    out = [float(times.min()) if times.size else np.nan]
    for size in CRACK_SIZES_PCT:
        k = np.searchsorted(cumulative, size - 1e-9)
        out.append(float(times[order][k]) if k < times.size else np.nan)
    return out


def averaged_yarn_stress(stress, family, volume, thickness_mm):
    """Sağlayıcının kuralı: aynı iplik ailesinin 0.125 mm içindeki elementlerinin
    hacim ağırlıklı ortalama stress tensörü (x-y periyodik, z'de sınırlı)."""
    dz, dxy = thickness_mm / GRID[0], CELL_MM / GRID[1]
    offsets = [(a, b, c) for a in range(-GRID[0], GRID[0] + 1) for b in range(-3, 4) for c in range(-3, 4)
               if (a * dz) ** 2 + (b * dxy) ** 2 + (c * dxy) ** 2 <= AVERAGING_RADIUS_MM ** 2 + 1e-12]

    def shift(x, a, b, c):
        x = np.roll(np.roll(x, b, 1), c, 2)
        out = np.zeros_like(x)
        if a > 0:
            out[a:] = x[:-a]
        elif a < 0:
            out[:a] = x[-a:]
        else:
            out = x
        return out

    averaged = np.zeros(stress.shape, dtype=np.float64)
    for member in (WARP, WEFT):
        weight = (family == member) * volume.astype(np.float64)
        weighted = stress * weight[..., None]
        total, norm = np.zeros_like(weighted), np.zeros_like(weight)
        for a, b, c in offsets:
            total += shift(weighted, a, b, c)
            norm += shift(weight, a, b, c)
        select = family == member
        averaged[select] = total[select] / norm[select][:, None]
    return averaged


def yarn_stress_measures(stress, family, tilt_deg):
    """İplik ekseninde s11, sigma_T+ (büyük asal), sigma_T- (küçük asal), tau_L."""
    rotation = rotation_matrices(family, tilt_deg)
    local = rotation @ to_tensor(np.moveaxis(stress, -1, 0)) @ np.swapaxes(rotation, -1, -2)
    s22, s33, t23 = local[..., 1, 1], local[..., 2, 2], local[..., 1, 2]
    middle, radius = (s22 + s33) / 2, np.sqrt(((s22 - s33) / 2) ** 2 + t23 ** 2)
    tau_l = np.sqrt(local[..., 0, 1] ** 2 + local[..., 0, 2] ** 2)
    return local[..., 0, 0], middle + radius, middle - radius, tau_l


def initiation_life(stress, family, tilt_deg, volume, thickness_mm):
    """Hasarsız stress'te her iplik elementinin log10 çatlama ömrü (redistribution yok).

    Hashin–Rotem (matrix tension/compression) ve fibre kriteri, fatigue strength'ler
    S–N tablosundan 0.01 adımla. Reçine ve 1e9'a kadar çatlamayan elementler
    NO_FAILURE_LOG_N alır. Minimumu, dataset'teki ilk çatlak cycle'ıdır.
    """
    averaged = averaged_yarn_stress(stress, family, volume, thickness_mm)
    yarn = family != RESIN
    s11, t_plus, t_minus, tau_l = yarn_stress_measures(averaged[yarn], family[yarn], tilt_deg[yarn])
    strengths = {name: np.interp(LOG_N_GRID, SN_TABLE[:, 0], SN_TABLE[:, k])
                 for k, name in enumerate(("XT", "XC", "YT", "YC", "S"), start=1)}
    tension = (np.maximum(t_plus, 0)[:, None] / strengths["YT"]) ** 2 + (tau_l[:, None] / strengths["S"]) ** 2
    compression = (np.minimum(t_minus, 0)[:, None] / strengths["YC"]) ** 2 + (tau_l[:, None] / strengths["S"]) ** 2
    fibre = np.abs(s11)[:, None] / np.where(s11[:, None] >= 0, strengths["XT"], strengths["XC"])
    failed = (np.maximum(np.sqrt(np.maximum(tension, compression)), fibre)) >= 1.0
    first = np.argmax(failed, axis=1)
    life = np.where(failed.any(axis=1), LOG_N_GRID[first], NO_FAILURE_LOG_N)
    out = np.full(family.shape, NO_FAILURE_LOG_N)
    out[yarn] = life
    measures = {"sigma_T": np.zeros(family.shape), "tau_L": np.zeros(family.shape)}
    measures["sigma_T"][yarn], measures["tau_L"][yarn] = t_plus, tau_l
    return out, measures


def build_growth_curves(data):
    """npz'deki 190 run için growth_curves.csv tablosu."""
    rows = []
    runs = load_runs()
    for i, job in enumerate(runs["job"]):
        curve = growth_curve(data["log10_cycles_to_crack"][i], data["yarn_family"][i],
                             data["element_volume_mm3"][i])
        rows.append({"job": int(job), **dict(zip(CURVE_COLUMNS, curve))})
    return pd.DataFrame(rows)


def load_curves():
    if not CURVES_FILE.is_file():
        raise ValueError(f"{CURVES_FILE} yok. Önce inspect-crack --data-dir <klasör> çalıştırın.")
    curves = pd.read_csv(CURVES_FILE)
    runs = load_runs()
    merged = runs.merge(curves, on="job", validate="one_to_one")
    if not np.allclose(merged["logN_first"], merged["first_crack_logN"], atol=1e-4):
        raise ValueError("growth_curves.csv ile runs.csv ilk çatlak değerleri uyuşmuyor.")
    return merged


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(prog="feng497 inspect-crack",
                                     description="Crack dataset'ini incele ve growth_curves.csv üret.")
    parser.add_argument("--data-dir", help=f"{NPZ_NAME} dosyasının bulunduğu klasör")
    args = parser.parse_args(argv)
    if args.data_dir:
        data = load_npz(args.data_dir)
        curves = build_growth_curves(data)
        curves.to_csv(CURVES_FILE, index=False)
        print(f"Yazıldı: {CURVES_FILE}")
    cells = load_curves()
    print(cells.groupby("role").size().rename("run").to_string())
    print("\nHer crack boyutunda log10 N (tüm runlar):")
    print(cells[list(CURVE_COLUMNS)].describe().loc[["count", "mean", "min", "max"]].round(2).to_string())
    print(f"\nSmax: {cells[LOAD_COLUMN].min():.1f}–{cells[LOAD_COLUMN].max():.1f} MPa, "
          f"ratio: {cells[RATIO_COLUMN].min():.3f}–{cells[RATIO_COLUMN].max():.3f}")
    print("İplik hacminin %1'i çatladığında x stiffness kaybı: "
          f"%{100 * (1 - cells['E_1'].min()):.2f} (en fazla)")


if __name__ == "__main__":
    main()


ELEMENT_FEATURES = (
    "life_minus_run_min", "life_rank_pct", "sigma_T", "tau_L", "neighbour_min_life", "neighbour_mean_life",
    "neighbour_low_life_share", "z_position", "yarn_family", "fibre_tilt_deg", "distance_to_resin",
    "sin_x_phase", "cos_x_phase", "sin_y_phase", "cos_y_phase", "Smax_MPa", "ratio",
)


def element_features(stress, family, tilt_deg, volume, thickness_mm, smax, ratio):
    """Crack haritası modeli için iplik elementlerinin özellikleri.

    Hepsi hasarsız (tek linear elastic FE çözümü) stress'ten ve geometriden gelir:
    initiation ömrü ve sıralaması, komşulukta düşük ömürlü element yoğunluğu,
    kalınlık içindeki konum, reçineye uzaklık ve unit cell içindeki faz.
    Dönüş: (n_yarn, len(ELEMENT_FEATURES)) dizi ve iplik maskesi.
    """
    from scipy import ndimage

    life, measures = initiation_life(stress, family, tilt_deg, volume, thickness_mm)
    yarn = family != RESIN
    run_min = life[yarn].min()
    modes = ("nearest", "wrap", "wrap")
    neighbour_min = ndimage.minimum_filter(life, size=(3, 5, 5), mode=modes)
    neighbour_mean = ndimage.uniform_filter(life, size=(3, 5, 5), mode=modes)
    low = (life <= np.percentile(life[yarn], 2)).astype(float)
    neighbour_low = ndimage.uniform_filter(low, size=(3, 7, 7), mode=modes)
    rank = np.zeros(family.shape)
    rank[yarn] = pd.Series(life[yarn]).rank(pct=True).to_numpy()
    distance = ndimage.distance_transform_edt(yarn)
    k, j, i = np.indices(family.shape)
    unit = GRID[1] // 2  # 4 mm hücre = 2 x 2 örgü periyodu
    phase_x, phase_y = 2 * np.pi * (i % unit) / unit, 2 * np.pi * (j % unit) / unit
    columns = [life - run_min, rank, measures["sigma_T"], measures["tau_L"], neighbour_min - run_min,
               neighbour_mean - run_min, neighbour_low, k / (GRID[0] - 1), family, tilt_deg, distance,
               np.sin(phase_x), np.cos(phase_x), np.sin(phase_y), np.cos(phase_y),
               np.full(family.shape, smax), np.full(family.shape, ratio)]
    return np.stack(columns, axis=-1)[yarn].astype(np.float32), yarn
