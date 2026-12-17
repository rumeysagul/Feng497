"""Geometri ve yükten crack growth curve; isteğe bağlı forecast.

Örnekler:
    python -m feng497 predict-crack --w-over-s 0.92 --T 0.24 --tm 0.014 --power 0.75 --smax 90
    python -m feng497 predict-crack ... --smax 90 --ratio 0.78
    python -m feng497 predict-crack ... --smax 90 --observed-size 0.5 --observed-logN 4.1
"""

import argparse
import hashlib
import io
import json

import joblib
import pandas as pd

from .crack import CRACK_SIZES_PCT, CURVE_COLUMNS
from .train_crack import METADATA_FILE, MODEL_FILE, OBSERVED_SIZES_PCT, predict_curve, predict_forecast, size_column


def load_model():
    if not MODEL_FILE.is_file() or not METADATA_FILE.is_file():
        raise ValueError("Crack modeli bulunamadı. Önce train-crack çalıştırın.")
    stored = MODEL_FILE.read_bytes()
    if hashlib.sha256(stored).hexdigest() != json.loads(METADATA_FILE.read_text(encoding="utf-8"))["model_sha256"]:
        raise ValueError("Crack modeli kayıtlı hash ile eşleşmiyor.")
    return joblib.load(io.BytesIO(stored))


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="feng497 predict-crack", description=__doc__.splitlines()[0])
    parser.add_argument("--w-over-s", type=float, required=True, help="iplik genişliği / aralık (0.85–0.99)")
    parser.add_argument("--T", type=float, required=True, help="hücre kalınlığı [mm] (0.21–0.28)")
    parser.add_argument("--tm", type=float, required=True, help="yüzey reçine kalınlığı [mm] (0.008–0.020)")
    parser.add_argument("--power", type=float, required=True, help="iplik kesit şekli (0.4–1.0)")
    parser.add_argument("--smax", type=float, required=True, help="maksimum cyclic stress [MPa], R = 0.1 (70–116)")
    parser.add_argument("--ratio", type=float, help="Smax / static_1pct_load (statik FE çözümünden, 0.62–0.92)")
    parser.add_argument("--observed-size", type=float, choices=OBSERVED_SIZES_PCT,
                        help="şu anki crack boyutu [% iplik hacmi]")
    parser.add_argument("--observed-logN", type=float, help="bu boyuta ulaşılan log10 N")
    args = parser.parse_args(argv)
    if (args.observed_size is None) != (args.observed_logN is None):
        parser.error("--observed-size ve --observed-logN birlikte verilmeli.")
    return args


def main(argv=None):
    args = parse_args(argv)
    cell = pd.DataFrame([{"w_over_s": args.w_over_s, "T_mm": args.T, "tm_mm": args.tm, "power": args.power,
                          "Smax_MPa": args.smax}])
    input_set = "geometry"
    if args.ratio is not None:
        cell["ratio"] = args.ratio
        input_set = "geometry_ratio"
    bundle = load_model()
    curve = predict_curve(bundle, cell, input_set).iloc[0]
    print(f"Crack growth curve (input: {input_set}), R = 0.1, x yönünde yük:")
    labels = ["ilk çatlak", *(f"%{s:g} iplik hacmi" for s in CRACK_SIZES_PCT)]
    for label, column in zip(labels, CURVE_COLUMNS):
        print(f"  {label:18s} log10 N = {curve[column]:5.2f}   (~{10 ** curve[column]:,.0f} cycle)")
    if args.observed_size is not None:
        cell[size_column(args.observed_size)] = args.observed_logN
        print(f"\nForecast: crack %{args.observed_size:g} boyutuna log10 N = {args.observed_logN:.2f}'de ulaştı.")
        for target in CRACK_SIZES_PCT:
            if target > args.observed_size:
                value = predict_forecast(bundle, cell, args.observed_size, target)[0]
                print(f"  %{target:g} boyutuna   log10 N = {value:5.2f}   (~{10 ** value:,.0f} cycle)")
    print("\nNot: Sonuçlar sağlayıcının progressive damage simülasyonunun ML kopyasıdır; deneyle doğrulanmadı.")


if __name__ == "__main__":
    main()
