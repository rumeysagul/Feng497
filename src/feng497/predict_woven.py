"""Kaydedilmiş skaler modelle örgü hücresinin rijitliğini ve çatlak yüklerini tahmin et.

Örnek:
    python -m feng497 predict-woven --w-over-s 0.92 --T 0.24 --tm 0.014 --power 0.75
"""

import argparse
import hashlib
import io
import json

import joblib
import pandas as pd

from .train_woven import predict_bundle
from .woven import (
    CRACK_DEFINITIONS, DEFINITION_LABELS, FATIGUE_LEVELS, INPUT_COLUMNS, LOAD_PATH_LABELS, LOAD_PATHS,
    MAIN_DEFINITION, METADATA_FILE, MODEL_FILE, crack_column,
)


def load_model():
    if not MODEL_FILE.is_file() or not METADATA_FILE.is_file():
        raise ValueError("Örgü modeli bulunamadı. Önce train-woven çalıştırın.")
    meta = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
    stored = MODEL_FILE.read_bytes()
    if hashlib.sha256(stored).hexdigest() != meta.get("model_sha256"):
        raise ValueError("Örgü modeli kayıtlı hash ile eşleşmiyor.")
    bundle = joblib.load(io.BytesIO(stored))
    if bundle["girdiler_sirayla"] != list(INPUT_COLUMNS):
        raise ValueError("Model girdi sırası eşleşmiyor.")
    return bundle


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="feng497 predict-woven", description=__doc__.splitlines()[0])
    parser.add_argument("--w-over-s", type=float, required=True, help="iplik genişliği / aralık (0.85–0.99)")
    parser.add_argument("--T", type=float, required=True, help="katman kalınlığı [mm] (0.21–0.28)")
    parser.add_argument("--tm", type=float, required=True, help="yüzey reçine kalınlığı [mm] (0.008–0.020)")
    parser.add_argument("--power", type=float, required=True, help="iplik kesit şekli (0.4–1.0)")
    parser.add_argument("--all", action="store_true", help="üç çatlak tanımını da göster")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cell = pd.DataFrame([{"w_over_s": args.w_over_s, "T_mm": args.T, "tm_mm": args.tm, "power": args.power}])
    predicted = predict_bundle(load_model(), cell).iloc[0]
    print("Homojen rijitlik (ML):")
    print(f"  Ex = Ey = {predicted['Ex_GPa']:.2f} GPa, nuxy = {predicted['nuxy']:.4f}, "
          f"Gxy = {predicted['Gxy_GPa']:.3f} GPa")
    definitions = CRACK_DEFINITIONS if args.all else (MAIN_DEFINITION,)
    for definition in definitions:
        print(f"\nİlk çatlak tepe yükü [MPa], {DEFINITION_LABELS[definition]} (R = 0.1):")
        table = pd.DataFrame(
            {level: [predicted[crack_column(definition, p, level)] for p in LOAD_PATHS]
             for level in ("static", *FATIGUE_LEVELS)},
            index=[LOAD_PATH_LABELS[p] for p in LOAD_PATHS])
        table.columns = ["statik", "10³ çevrim", "10⁶ çevrim"]
        print(table.round(2).to_string())
    print("\nNot: y yönü x ile aynıdır (dengeli örgü). Sonuçlar sağlayıcının FE + yorulma "
          "modelinin ML kopyasıdır; fiziksel deneyle doğrulanmamıştır.")


if __name__ == "__main__":
    main()
