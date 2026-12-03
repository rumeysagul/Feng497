"""Düz örgü (plain-weave) karbon/epoksi tek katman: veri, girdiler ve hedefler.

Her satır bir birim hücredir. Tek katmanda hem 0° (çözgü, x boyunca) hem 90°
(atkı, y boyunca) iplikleri vardır. ANSYS çözümü veri sağlayıcısına aittir;
burada yalnızca dört geometri girdisinden ML tahmini yapılır.
"""

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .paths import PROJECT_ROOT

DATASET_VERSION = "woven_dataset_v2"
DATA_DIR = PROJECT_ROOT / "data" / "raw" / DATASET_VERSION
DATA_FILE = DATA_DIR / "results.csv"
SPLIT_FILE = DATA_DIR / "split.csv"
MODELS_DIR = PROJECT_ROOT / "models" / "woven_v1"
REPORTS_DIR = PROJECT_ROOT / "reports" / "woven_v1"
MODEL_FILE = MODELS_DIR / "woven_gpr.joblib"
METADATA_FILE = MODELS_DIR / "model_info.json"

INPUT_COLUMNS = ("w_over_s", "T_mm", "tm_mm", "power")
INPUT_LABELS = {
    "w_over_s": "iplik genişliği / aralık",
    "T_mm": "katman kalınlığı [mm]",
    "tm_mm": "yüzeylerdeki reçine kalınlığı [mm]",
    "power": "iplik kesit şekli (1 = elips)",
}
# Veri sağlayıcısının Latin hypercube aralıkları (README, bölüm 2).
INPUT_BOUNDS = {
    "w_over_s": (0.85, 0.99),
    "T_mm": (0.21, 0.28),
    "tm_mm": (0.008, 0.020),
    "power": (0.4, 1.0),
}
TEST_FRACTION = 0.2
SPLIT_RANDOM_STATE = 42

STIFFNESS_TARGETS = ("Ex_GPa", "nuxy", "Gxy_GPa")
# Dengeli örgüde y yükü x yüküyle aynı sonucu verir; bu yüzden ayrı model yok.
LOAD_PATHS = ("x", "biax", "shear")
LOAD_PATH_LABELS = {"x": "x (veya y) çekme", "biax": "eşit iki eksenli çekme", "shear": "düzlem içi kayma"}
CRACK_DEFINITIONS = ("first_crack", "crack_0.1pct_vol", "crack_1pct_vol")
DEFINITION_LABELS = {
    "first_crack": "en kötü tek eleman",
    "crack_0.1pct_vol": "iplik hacminin %0.1'i",
    "crack_1pct_vol": "iplik hacminin %1'i",
}
FATIGUE_LEVELS = ("1e3", "1e6")
MAIN_DEFINITION = "crack_1pct_vol"  # Sağlayıcıya göre mesh'e en az duyarlı tanım.


def crack_column(definition, path, level="static"):
    return f"{definition}_{path}_{level}_MPa"


STATIC_TARGETS = tuple(crack_column(d, p) for p in LOAD_PATHS for d in CRACK_DEFINITIONS)
FATIGUE_TARGETS = tuple(
    crack_column(d, p, n) for p in LOAD_PATHS for d in CRACK_DEFINITIONS for n in FATIGUE_LEVELS)


def make_woven_gpr():
    """Dört girdili log hedefli GPR.

    Projedeki ortak GPR ile aynı çekirdek; yalnızca gürültü üst sınırı 1'e
    açıldı, çünkü en kötü eleman hedefleri mesh'e duyarlıdır (README 4c).
    """
    kernel = (
        ConstantKernel(1.0) * Matern(length_scale=np.ones(len(INPUT_COLUMNS)), nu=2.5)
        + WhiteKernel(1e-4, (1e-10, 1.0))
    )
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=2, random_state=0)
    return TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), gp), func=np.log, inverse_func=np.exp)


class LightGPR:
    """Eğitilmiş log hedefli GPR'nin yalnızca ortalama tahmini için hafif kopyası.

    sklearn GPR kaydı 800x800 Cholesky matrisi taşır (~5 MB). Ortalama tahmin
    için gereken tek şey ölçekleyici, öğrenilen çekirdek, eğitim noktaları ve
    alpha_ vektörüdür. Tahminler orijinal modelle aynıdır (testte kontrol edilir).
    """

    def __init__(self, model):
        scaler, gp = model.regressor_.steps[0][1], model.regressor_.steps[-1][1]
        self.scaler = scaler
        self.kernel_ = gp.kernel_
        self.X_train_ = gp.X_train_
        self.alpha_ = gp.alpha_
        self.y_mean_ = gp._y_train_mean
        self.y_std_ = gp._y_train_std

    def predict(self, X):
        scaled = self.scaler.transform(X)
        log_value = self.kernel_(scaled, self.X_train_) @ self.alpha_
        return np.exp(self.y_std_ * log_value + self.y_mean_)


def validate_inputs(cells):
    missing = set(INPUT_COLUMNS).difference(cells.columns)
    if missing:
        raise ValueError(f"Eksik girdi sütunları: {sorted(missing)}")
    values = cells[list(INPUT_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Girdiler eksiksiz ve sonlu sayılar olmalı.")
    for column, (low, high) in INPUT_BOUNDS.items():
        if not cells[column].between(low, high).all():
            raise ValueError(f"{column} eğitim kapsamı dışında: [{low:g}, {high:g}].")


def make_features(cells):
    """Yalnızca dört geometri girdisi; ANSYS sonuçları asla girdi olmaz."""
    validate_inputs(cells)
    return cells[list(INPUT_COLUMNS)].astype(float).copy()


def make_split(cells):
    """Sabit tohumla %80 eğitim / %20 test. Sonuç split.csv'ye yazılır."""
    train, test = train_test_split(
        cells["case"].to_numpy(), test_size=TEST_FRACTION, random_state=SPLIT_RANDOM_STATE)
    split = pd.DataFrame({"case": np.concatenate([train, test]),
                          "split": ["train"] * len(train) + ["test"] * len(test)})
    return split.sort_values("case").reset_index(drop=True)


def validate_cells(cells):
    targets = [*STIFFNESS_TARGETS, *STATIC_TARGETS, *FATIGUE_TARGETS]
    missing = {"case", "split", *INPUT_COLUMNS, *targets}.difference(cells.columns)
    if missing:
        raise ValueError(f"Eksik örgü veri sütunları: {sorted(missing)}")
    if cells["case"].duplicated().any():
        raise ValueError("Hücre numaraları benzersiz olmalı.")
    if set(cells["split"]) != {"train", "test"}:
        raise ValueError("Beklenen gruplar: train, test.")
    validate_inputs(cells)
    if not np.isfinite(cells[targets].to_numpy(dtype=float)).all() or (cells[targets] <= 0).any().any():
        raise ValueError("Hedefler pozitif ve sonlu olmalı.")
    for path in LOAD_PATHS:
        for definition in CRACK_DEFINITIONS:
            static = cells[crack_column(definition, path)]
            n3 = cells[crack_column(definition, path, "1e3")]
            n6 = cells[crack_column(definition, path, "1e6")]
            if not ((static > n3) & (n3 > n6)).all():
                raise ValueError("Yorulma yükleri statik > 1e3 > 1e6 sırasında olmalı.")


def load_cells(path=DATA_FILE, split_path=SPLIT_FILE):
    cells = pd.read_csv(path)
    if not split_path.is_file():
        raise ValueError(f"{split_path} bulunamadı. Önce inspect-woven çalıştırın.")
    split = pd.read_csv(split_path)
    if set(split["case"]) != set(cells["case"]):
        raise ValueError("split.csv ve results.csv aynı hücreleri içermiyor.")
    cells = cells.merge(split, on="case", validate="one_to_one")
    validate_cells(cells)
    return cells


def main():
    cells = pd.read_csv(DATA_FILE)
    if not SPLIT_FILE.is_file():
        make_split(cells).to_csv(SPLIT_FILE, index=False)
        print(f"Yeni eğitim/test ayrımı yazıldı: {SPLIT_FILE}")
    cells = load_cells()
    print("Malzeme: T300/BSL914C düz örgü karbon/epoksi, tek katman (0° çözgü + 90° atkı)")
    print(cells.groupby("split").size().rename("hücre").to_string())
    print("\nGirdiler:")
    for column in INPUT_COLUMNS:
        print(f"  {column:9s} {cells[column].min():.4f} – {cells[column].max():.4f}  {INPUT_LABELS[column]}")
    print("\nHasar modu (tüm hücreler):", cells["mode_x_static"].value_counts().to_dict())
    print("x ve y statik ilk çatlak en büyük bağıl fark:",
          f"{(cells['first_crack_x_static_MPa'] / cells['first_crack_y_static_MPa'] - 1).abs().max():.1e}")
    print("\nYorulma / statik oranı (ortalama ± standart sapma):")
    for path in LOAD_PATHS:
        static = cells[crack_column(MAIN_DEFINITION, path)]
        parts = []
        for level in FATIGUE_LEVELS:
            ratio = cells[crack_column(MAIN_DEFINITION, path, level)] / static
            parts.append(f"{level}: {ratio.mean():.4f} ± {ratio.std():.4f}")
        print(f"  {path:5s} " + ", ".join(parts))


if __name__ == "__main__":
    main()
