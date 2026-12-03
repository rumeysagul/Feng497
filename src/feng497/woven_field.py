"""Örgü hücresinde eleman bazında gerilme alanı: eksen dönüşümü, simetri ve yorulma hesabı.

Her hücre 16 x 64 x 64 = 65 536 elemanlık bir ızgaradır ([z, y, x] sırası).
Veri setinde üç birim makro şekil değiştirme (exx, eyy, gxy = 1e-3) için altı
gerilme bileşeni vardır: sx, sy, sz, sxy, syz, sxz [MPa].

Dengeli örgüde eyy yükü, exx yükünün z ekseni etrafında 90° döndürülmüş halidir.
Bu yüzden model yalnızca exx ve gxy alanlarını öğrenir; eyy buradan türetilir.
Yorulma hesabı veri sağlayıcısının yöntemiyle aynıdır (pipeline/fatigue_woven.py):
Shokrieh–Lessard S–N + Hashin–Rotem, yalnızca iplik elemanlarında.
"""

import importlib.util

import numpy as np

from .woven import DATA_DIR, INPUT_COLUMNS, PROJECT_ROOT

FIELD_MODELS_DIR = PROJECT_ROOT / "models" / "woven_field_v1"
FIELD_REPORTS_DIR = PROJECT_ROOT / "reports" / "woven_field_v1"
FIELD_MODEL_FILE = FIELD_MODELS_DIR / "woven_stress_field.joblib"
FIELD_METADATA_FILE = FIELD_MODELS_DIR / "model_info.json"

GRID = (16, 64, 64)
COMPONENTS = ("sx", "sy", "sz", "sxy", "syz", "sxz")
# Aynı sıra iplik ekseninde: 1 = fiber, 2-3 = enine düzlem.
LOCAL_COMPONENTS = ("s11", "s22", "s33", "s12", "s23", "s13")
LOADS = ("exx", "eyy", "gxy")
UNIT_STRAIN = 1e-3
LEARNED_LOADS = ("exx", "gxy")
# İplik ekseninde eyy alanı, exx alanının döndürülmüşüdür (iplik elemanlarında
# s11, s22, s33, s12 için doğrulandı). s23 ve s13'te eğim yönü nedeniyle işaret
# konuma göre değiştiği için bu ikisi eyy yükü için ayrıca öğrenilir.
EYY_LOCAL_FROM_EXX = ("s11", "s22", "s33", "s12")
EYY_LOCAL_LEARNED = ("s23", "s13")
# exx alanındaki bileşen -> eyy alanındaki karşılığı ve işareti (90° dönme).
EYY_FROM_EXX = {"sy": ("sx", 1), "sx": ("sy", 1), "sz": ("sz", 1),
                "sxy": ("sxy", -1), "sxz": ("syz", -1), "syz": ("sxz", 1)}
FATIGUE_PATHS = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "biax": (1.0, 1.0, 0.0), "shear": (0.0, 0.0, 1.0)}
FATIGUE_LEVELS = {"static": None, "1e3": 3.0, "1e6": 6.0}
STRESS_RATIO = 0.1
VOLUME_FRACTIONS = {"crack_0.1pct_vol": 1e-3, "crack_1pct_vol": 1e-2}
WARP, WEFT, MATRIX = 2, 3, 0


def rotate_to_y(field):
    """x yönündeki alanı 90° döndür: sonuç[..., j, i] = alan[..., 63 - i, j]."""
    return np.swapaxes(np.asarray(field)[..., ::-1, :], -1, -2)


def eyy_from_exx(exx):
    """(6, 16, 64, 64) exx alanından eyy alanını üret."""
    index = {name: k for k, name in enumerate(COMPONENTS)}
    out = np.empty_like(exx)
    for target, (source, sign) in EYY_FROM_EXX.items():
        out[index[target]] = sign * rotate_to_y(exx[index[source]])
    return out


def homogenized_stiffness(stress, volume):
    """Hacim ağırlıklı ortalama gerilmeden düzlem içi rijitlik [GPa].

    Satırlar sx, sy, txy; sütunlar exx, eyy, gxy birim yükleri.
    """
    weights = volume / volume.sum()
    rows = [COMPONENTS.index(c) for c in ("sx", "sy", "sxy")]
    mean = np.einsum("lczyx,zyx->lc", stress[:, rows].astype(np.float64), weights)
    return mean.T / UNIT_STRAIN / 1e3


def load_provider_fatigue_model(data_dir=DATA_DIR):
    """Sağlayıcının S–N kodunu (fatigue_model.py) değiştirmeden yükle."""
    path = data_dir / "pipeline" / "fatigue_model.py"
    spec = importlib.util.spec_from_file_location("woven_provider_fatigue_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fatigue_strengths(data_dir=DATA_DIR):
    """Her çevrim seviyesi için XT, XC, YT, YC, S [MPa] (T300/BSL914C, R = 0.1)."""
    provider = load_provider_fatigue_model(data_dir)
    table = provider.T300_914C
    result = {}
    for level, log_n in FATIGUE_LEVELS.items():
        if log_n is None:
            result[level] = [table[k] for k in ("XT", "XC", "YT", "YC", "S")]
        else:
            def strength(mode, sign):
                return float(provider.fatigue_strength(mode, sign, STRESS_RATIO, log_n, table)[0])
            result[level] = [strength("fibre", 1), strength("fibre", -1), strength("transverse", 1),
                             strength("transverse", -1), strength("shear", 1)]
    return result


def rotation_matrices(family, tilt_deg):
    """Her eleman için küresel -> iplik ekseni dönme matrisi (..., 3, 3).

    1 = fiber yönü. Çözgü (x boyunca) y ekseni etrafında, atkı (y boyunca) x ekseni
    etrafında eğiktir (sağlayıcının yarn_frame tanımı). Reçinede birim matristir.
    """
    family = np.asarray(family)
    angle = np.radians(np.asarray(tilt_deg, dtype=np.float64))
    c, s = np.cos(angle), np.sin(angle)
    zero, one = np.zeros_like(c), np.ones_like(c)
    warp = np.stack([np.stack([c, zero, s], -1), np.stack([zero, one, zero], -1), np.stack([-s, zero, c], -1)], -2)
    weft = np.stack([np.stack([zero, c, s], -1), np.stack([-one, zero, zero], -1), np.stack([zero, -s, c], -1)], -2)
    identity = np.broadcast_to(np.eye(3), warp.shape)
    return np.where((family == WARP)[..., None, None], warp,
                    np.where((family == WEFT)[..., None, None], weft, identity))


def to_tensor(components):
    """(6, ...) [xx, yy, zz, xy, yz, xz] -> (..., 3, 3)."""
    xx, yy, zz, xy, yz, xz = components
    return np.stack([np.stack([xx, xy, xz], -1), np.stack([xy, yy, yz], -1), np.stack([xz, yz, zz], -1)], -2)


def from_tensor(tensor):
    """(..., 3, 3) -> (6, ...) aynı bileşen sırasıyla."""
    return np.stack([tensor[..., 0, 0], tensor[..., 1, 1], tensor[..., 2, 2],
                     tensor[..., 0, 1], tensor[..., 1, 2], tensor[..., 0, 2]])


def to_local(stress, rotation):
    """Küresel (6, ...) gerilmeyi iplik eksenine çevir: R S Rᵀ."""
    return from_tensor(rotation @ to_tensor(stress) @ np.swapaxes(rotation, -1, -2))


def to_global(local, rotation):
    """İplik eksenindeki (6, ...) gerilmeyi küresel eksene geri çevir: Rᵀ L R."""
    return from_tensor(np.swapaxes(rotation, -1, -2) @ to_tensor(local) @ rotation)


def yarn_measures(local):
    """İplik ekseninde (6, n) gerilmeden s11, sigma_T ve tau_L.

    sigma_T: 2-3 düzlemindeki büyüklükçe en büyük asal gerilme (işaretiyle),
    tau_L = sqrt(t12² + t13²) — sağlayıcının 3B -> Hashin–Rotem indirgemesi.
    """
    s11, s22, s33, t12, t23, t13 = local
    middle, radius = (s22 + s33) / 2, np.sqrt(((s22 - s33) / 2) ** 2 + t23 ** 2)
    first, second = middle + radius, middle - radius
    sigma_t = np.where(np.abs(first) >= np.abs(second), first, second)
    return s11, sigma_t, np.sqrt(t12 ** 2 + t13 ** 2)


def first_crack_loads(local_stress, family, volume, stiffness_gpa, strengths):
    """Bir hücre için ilk çatlak yükleri [MPa]: yol x tanım x çevrim seviyesi.

    local_stress: (3, 6, 16, 64, 64) birim şekil değiştirme alanları, iplik ekseninde.
    Sağlayıcının cell_fatigue fonksiyonuyla aynı hesap; reçine cepleri kontrol edilmez.
    """
    yarn = np.asarray(family).reshape(-1) != MATRIX
    unit = np.asarray(local_stress).reshape(3, 6, -1)[:, :, yarn].astype(np.float64)
    compliance = np.linalg.inv(np.asarray(stiffness_gpa) * 1e3)
    yarn_volume = np.asarray(volume).reshape(-1)[yarn]
    result = {}
    for path, direction in FATIGUE_PATHS.items():
        strain = compliance @ np.array(direction)
        s11, sigma_t, tau_l = yarn_measures(np.tensordot(strain / UNIT_STRAIN, unit, axes=(0, 0)))
        for level, (xt, xc, yt, yc, s) in strengths.items():
            x_strength = np.where(s11 >= 0, xt, xc)
            y_strength = np.where(sigma_t >= 0, yt, yc)
            with np.errstate(divide="ignore"):
                fibre = x_strength / np.abs(s11)
                matrix = 1.0 / np.sqrt((sigma_t / y_strength) ** 2 + (tau_l / s) ** 2)
            factor = np.minimum(fibre, matrix)
            result[f"first_crack_{path}_{level}_MPa"] = float(factor.min())
            order = np.argsort(factor)
            cumulative = np.cumsum(yarn_volume[order]) / yarn_volume.sum()
            for name, fraction in VOLUME_FRACTIONS.items():
                result[f"{name}_{path}_{level}_MPa"] = float(factor[order][np.searchsorted(cumulative, fraction)])
    return result


def stress_for_macro_load(stress, stiffness_gpa, sigma_x, sigma_y, tau_xy):
    """Verilen makro gerilme [MPa] için eleman gerilmeleri (6, 16, 64, 64)."""
    strain = np.linalg.solve(np.asarray(stiffness_gpa) * 1e3, np.array([sigma_x, sigma_y, tau_xy], float))
    return np.tensordot(strain / UNIT_STRAIN, stress.astype(np.float64), axes=(0, 0))


class FieldBlock:
    """Bir alan bloğu: PCA (float16 saklanır) + paylaşılan çekirdekli GPR ortalaması."""

    def __init__(self, pca, gp_pipeline):
        self.mean_ = pca.mean_.astype(np.float16)
        self.components_ = pca.components_.astype(np.float16)
        scaler, gp = gp_pipeline.steps[0][1], gp_pipeline.steps[-1][1]
        self.scaler = scaler
        self.kernel_ = gp.kernel_
        self.X_train_ = gp.X_train_
        self.alpha_ = gp.alpha_
        self.y_mean_ = gp._y_train_mean
        self.y_std_ = gp._y_train_std

    def predict_scores(self, X):
        scaled = self.scaler.transform(X)
        return self.y_std_ * (self.kernel_(scaled, self.X_train_) @ self.alpha_) + self.y_mean_

    def predict(self, X):
        scores = self.predict_scores(X)
        return (scores @ self.components_.astype(np.float32) + self.mean_.astype(np.float32)).reshape(
            (len(scores), *GRID))


def block_names():
    """Modeldeki alan blokları: küresel gerilme, iplik ekseni gerilmesi, geometri."""
    names = [f"global_{load}_{c}" for load in LEARNED_LOADS for c in COMPONENTS]
    names += [f"local_{load}_{c}" for load in LEARNED_LOADS for c in LOCAL_COMPONENTS]
    names += [f"local_eyy_{c}" for c in EYY_LOCAL_LEARNED]
    return names + ["warp", "tilt", "volume"]


def predict_fields(bundle, features):
    """Dört girdiden hücre alanlarını tahmin et.

    Küresel alan (görselleştirme, rijitlik) ve iplik ekseni alanı (yorulma) ayrı
    öğrenilir: sınırda yanlış sınıflanan birkaç elemanda eksen dönüşümü büyük
    fiber gerilmesini yanlış bileşene taşıyabileceği için iki alan birbirinden
    türetilmez. eyy yükü simetriyle tamamlanır.
    Dönüş (n hücre): stress ve local (n, 3, 6, 16, 64, 64), family, tilt, volume, C_GPa (n, 3, 3).
    """
    X = features[list(INPUT_COLUMNS)]
    blocks = bundle["blocks"]
    n = len(X)
    warp = blocks["warp"].predict(X)
    weft = rotate_to_y(warp)
    family = np.where((warp > 0.5) & (warp >= weft), WARP, np.where(weft > 0.5, WEFT, MATRIX)).astype(np.int8)
    tilt = blocks["tilt"].predict(X)
    volume = np.maximum(blocks["volume"].predict(X), 1e-9)
    stress = np.empty((n, 3, 6, *GRID), dtype=np.float32)
    local = np.empty_like(stress)
    for load in LEARNED_LOADS:
        for c, component in enumerate(COMPONENTS):
            stress[:, LOADS.index(load), c] = blocks[f"global_{load}_{component}"].predict(X)
        for c, component in enumerate(LOCAL_COMPONENTS):
            local[:, LOADS.index(load), c] = blocks[f"local_{load}_{component}"].predict(X)
    eyy, exx = LOADS.index("eyy"), LOADS.index("exx")
    for component in EYY_LOCAL_LEARNED:
        local[:, eyy, LOCAL_COMPONENTS.index(component)] = blocks[f"local_eyy_{component}"].predict(X)
    for k in range(n):
        stress[k, eyy] = eyy_from_exx(stress[k, exx])
        for component in EYY_LOCAL_FROM_EXX:
            c = LOCAL_COMPONENTS.index(component)
            local[k, eyy, c] = rotate_to_y(local[k, exx, c])
    stiffness = np.stack([homogenized_stiffness(stress[k], volume[k]) for k in range(n)])
    return {"stress": stress, "local": local, "family": family, "tilt": tilt, "volume": volume,
            "C_GPa": stiffness}
