"""Study A lif–reçine arayüzünde tam ayrılma tahmini."""

import json
from dataclasses import dataclass
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .paths import PROJECT_ROOT

MODEL_DIR = PROJECT_ROOT / "models" / "studya_v1"
REPORT_DIR = PROJECT_ROOT / "reports" / "studya_v1"
MODEL_FILE = MODEL_DIR / "arayuz_ayrilma_modeli.json"
FEATURES = ("kusur_lif_araligi_um", "kusur_yuk_yonu_hizasi", "en_yakin_lif_araligi_um", "ikinci_lif_araligi_um")
TARGET = "tam_ayrilmis_lif_recine_yuzeyi_pct"
STRAIN_MIN, STRAIN_MAX = 0.02, 0.90
STRAIN_TOL = 1e-7


@dataclass(frozen=True)
class StudyACase:
    seed: int
    features: np.ndarray
    strain: np.ndarray
    separation: np.ndarray
    ran_to_end: bool


def geometry_features(data):
    """16 liften, başlangıç kusurunun yakın çevresini sıra bağımsız özetle."""
    centres = np.asarray(data["C"], dtype=float)
    defect = np.asarray(data["flaw"], dtype=float)
    cell = np.array([float(data["Lx"]), float(data["Ly"])])
    radius = float(data["r"])
    if centres.shape != (16, 2) or defect.shape != (4,):
        raise ValueError("Study A girdisi 16 lif merkezi ve dört kusur parametresi içermeli.")
    if not np.isfinite(np.r_[centres.ravel(), defect, cell, radius]).all() or (cell <= 0).any() or radius <= 0:
        raise ValueError("Lif yerleşimi veya hücre boyutları geçersiz.")
    offsets = (centres - defect[:2] + cell / 2) % cell - cell / 2
    distances = np.linalg.norm(offsets, axis=1)
    nearest = int(np.argmin(distances))
    distance = distances[nearest]
    if distance == 0:
        raise ValueError("Kusur ve en yakın lif merkezi çakışıyor.")
    neighbours = (centres - centres[nearest] + cell / 2) % cell - cell / 2
    gaps = np.sort(np.linalg.norm(neighbours, axis=1))[1:3] - 2 * radius
    return np.array([distance - radius, (offsets[nearest, 1] / distance)**2, *gaps])


def load_case(archive, seed, ran_to_end):
    base = f"StudyA_dataset/seed{seed:02d}"
    curve = pd.read_csv(BytesIO(archive.read(f"{base}_curve.csv")))
    strain = curve["strain_pct"].to_numpy(dtype=float)
    with np.load(BytesIO(archive.read(f"{base}_data.npz")), allow_pickle=False) as data:
        features = geometry_features(data)
        damage = data["damage_index"]
        interface = data["coh_kind"] == 0
        if (
            damage.shape != (len(curve), len(interface))
            or not np.isfinite(damage).all()
            or not interface.any()
            or not np.allclose(strain, data["strain_pct"], rtol=0, atol=STRAIN_TOL)
        ):
            raise ValueError(f"Seed {seed}: hasar boyutları veya gerinim kayıtları eşleşmiyor.")
        count = np.count_nonzero(damage[:, interface] >= 1, axis=1)
        if not np.array_equal(count, curve["sep_interface"]):
            raise ValueError(f"Seed {seed}: tam ayrılma sayıları eşleşmiyor.")
        separation = 100.0 * count / interface.sum()
    if (
        len(strain) < 2 or not np.isfinite(strain).all() or (np.diff(strain) <= 0).any()
        or not curve["seed"].eq(seed).all()
        or abs(strain[0] - STRAIN_MIN) > STRAIN_TOL
        or strain[-1] > STRAIN_MAX + STRAIN_TOL
        or bool(ran_to_end) != bool(abs(strain[-1] - STRAIN_MAX) <= STRAIN_TOL)
    ):
        raise ValueError(f"Seed {seed}: simülasyon adımları veya bitiş kaydı geçersiz.")
    return StudyACase(seed, features, strain, separation, bool(ran_to_end))


def load_dataset(path):
    with ZipFile(path) as archive:
        summary = pd.read_csv(BytesIO(archive.read("StudyA_dataset/summary.csv")))
        if (
            summary["seed"].duplicated().any()
            or set(summary["seed"]) != {*range(1, 23), 25}
            or not pd.api.types.is_bool_dtype(summary["ran_to_end"])
        ):
            raise ValueError("Study A özetindeki simülasyon kimlikleri veya bitiş durumları geçersiz.")
        return [load_case(archive, row.seed, row.ran_to_end)
                for row in summary.sort_values("seed").itertuples(index=False)]


def fit(cases, bandwidth):
    """Geometri uzaklığını eğitim simülasyonlarıyla ölçekle ve eğrileri sakla."""
    geometry = np.array([case.features for case in cases])
    centre = geometry.mean(axis=0)
    scale = geometry.std(axis=0)
    scale[scale == 0] = 1
    return {
        "target": TARGET, "features": list(FEATURES), "bandwidth": bandwidth,
        "centre": centre.tolist(), "scale": scale.tolist(),
        "curves": [
            {"seed": case.seed, "geometry_scaled": g.tolist(),
             "strain_pct": case.strain.tolist(), "separation_pct": case.separation.tolist()}
            for case, g in zip(cases, (geometry - centre) / scale)
        ],
    }


def predict(model, geometry, strain):
    """Her gerinimde o adıma ulaşmış eğitim eğrilerinin ağırlıklı ortalaması."""
    query = np.asarray(strain, dtype=float)
    if (
        query.ndim != 1 or not len(query) or not np.isfinite(query).all()
        or (query < STRAIN_MIN - STRAIN_TOL).any() or (query > STRAIN_MAX + STRAIN_TOL).any()
    ):
        raise ValueError(f"Gerinim %{STRAIN_MIN:g} ile %{STRAIN_MAX:g} arasında olmalı.")
    if model["target"] != TARGET or model["features"] != list(FEATURES):
        raise ValueError("Modelin hedefi veya geometri girdileri bu sürümle eşleşmiyor.")
    geometry = (np.asarray(geometry) - model["centre"]) / model["scale"]
    stored = model["curves"]
    values, available = [], []
    for item in stored:
        steps = item["strain_pct"]
        values.append(np.interp(query, steps, item["separation_pct"]))
        available.append((query >= steps[0] - STRAIN_TOL) & (query <= steps[-1] + STRAIN_TOL))
    available = np.asarray(available)
    support = available.sum(axis=0)
    if not (support > 0).all():
        raise ValueError("İstenen gerinimi gözlemleyen eğitim simülasyonu yok.")
    log_weights = np.zeros(len(stored))
    if model["bandwidth"] is not None:
        distances = np.mean((geometry - np.array([item["geometry_scaled"] for item in stored]))**2, axis=1)
        log_weights = -0.5 * distances / model["bandwidth"]**2
    log_weights = np.where(available, log_weights[:, None], -np.inf)
    weights = np.exp(log_weights - log_weights.max(axis=0))
    separation = (weights * values).sum(axis=0) / weights.sum(axis=0)
    return separation, support


def read_model(path=MODEL_FILE):
    return json.loads(path.read_text(encoding="utf-8"))
