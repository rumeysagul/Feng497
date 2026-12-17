"""Study A'da seçili lif yerleşimi için ayrılma eğrisini hesapla."""

import argparse
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

from .studya import MODEL_FILE, geometry_features, predict, read_model


def main(argv=None):
    parser = argparse.ArgumentParser(prog="feng497 predict-studya",
                                     description="Gerinimin her adımında ayrılan arayüz yüzdesini tahmin et.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--dataset", type=Path, help="StudyA_dataset.zip içinden yalnızca geometriyi oku.")
    inputs.add_argument("--geometry", type=Path, help="Uyumlu Study A NPZ geometri dosyası.")
    parser.add_argument("--seed", type=int, help="ZIP içindeki simülasyon numarası.")
    parser.add_argument("--strain-pct", type=float, help="Tek çekme adımı. Verilmezse 45 adımlık eğri hesaplanır.")
    parser.add_argument("--output", type=Path, help="Tahminleri CSV olarak yaz.")
    args = parser.parse_args(argv)
    if (args.dataset is not None) != (args.seed is not None):
        parser.error("--seed sadece --dataset ile birlikte kullanılır ve ZIP için zorunludur.")
    if not MODEL_FILE.is_file():
        parser.error("Study A modeli bulunamadı. Önce train-studya --dataset <zip> çalıştırın.")
    try:
        geometry = args.geometry
        if args.dataset is not None:
            with ZipFile(args.dataset) as archive:
                geometry = BytesIO(archive.read(f"StudyA_dataset/seed{args.seed:02d}_data.npz"))
        with np.load(geometry, allow_pickle=False) as data:
            features = geometry_features(data)
        strain = np.array([args.strain_pct]) if args.strain_pct is not None else np.linspace(0.02, 0.90, 45)
        model = read_model()
        separation, support = predict(model, features, strain)
        table = pd.DataFrame({"gerinim_pct": strain, "tahmini_ayrilma_pct": separation,
                              "egitim_destegi": support})
        if args.output is not None:
            table.to_csv(args.output, index=False)
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        parser.error(str(error))
    if args.output is not None:
        print(f"Tahminler: {args.output}")
    else:
        print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
