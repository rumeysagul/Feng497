"""Lug tasarım parametrelerinden ilk çatlak, çatlak büyüme eğrisi, rijitlik ve forecast tahmini.

Örnekler:
    python -m feng497 predict-lug --D 10 --W-over-D 3.0 --e-over-D 2.5 --n-plies 12 --frac-45 0.5
    python -m feng497 predict-lug --D 10 --W-over-D 3.0 --e-over-D 2.5 --n-plies 12 --frac-45 0.5 --F-max 2200
    python -m feng497 predict-lug --D 10 --W-over-D 3.0 --e-over-D 2.5 --n-plies 12 --frac-45 0.0 --load-ratio 0.78
    python -m feng497 predict-lug ... --F-max 2200 --observed-size 0.5 --observed-logN 4.1
"""

import argparse
import hashlib
import io
import json

import joblib
import pandas as pd

from .lug import (
    CRACK_SIZES_PCT,
    FIRST_CRACK_TARGETS,
    GROWTH_CURVE_COLUMNS,
    STIFFNESS_COLUMNS,
    growth_logn_col,
)
from .train_lug import (
    METADATA_FILE,
    MODEL_FILE,
    OBSERVED_SIZES_PCT,
    predict_first_crack,
    predict_forecast,
    predict_growth_curve,
    predict_stiffness,
)


def load_model():
    if not MODEL_FILE.is_file() or not METADATA_FILE.is_file():
        raise ValueError("Lug modeli bulunamadı. Önce `python -m feng497 train-lug` çalıştırın.")
    raw = MODEL_FILE.read_bytes()
    expected = json.loads(METADATA_FILE.read_text(encoding="utf-8"))["model_sha256"]
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Lug modeli kayıtlı SHA-256 hash ile eşleşmiyor.")
    return joblib.load(io.BytesIO(raw))


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="feng497 predict-lug", description=__doc__.splitlines()[0])
    parser.add_argument("--D", type=float, required=True, help="delik çapı [mm] (6–14)")
    parser.add_argument("--W-over-D", type=float, required=True, help="genişlik / D (2.0–4.5)")
    parser.add_argument("--e-over-D", type=float, required=True, help="delik merkezi - serbest uç / D (1.5–4.0)")
    parser.add_argument("--n-plies", type=int, required=True, choices=(8, 12, 16), help="katman sayısı (8, 12, 16)")
    parser.add_argument("--frac-45", type=float, required=True, help="±45° katman oranı (0.0–0.75)")
    parser.add_argument("--F-max", type=float, help="maksimum çevrimsel pim kuvveti [N], R=0.1 (700–5200)")
    parser.add_argument("--load-ratio", type=float, help="F_max / statik %%1 yük oranı (0.62–0.92)")
    parser.add_argument("--observed-size", type=float, choices=OBSERVED_SIZES_PCT,
                        help="gözlenen çatlak boyutu [%% iplik hacmi]")
    parser.add_argument("--observed-logN", type=float, help="gözlenen log10(N)")
    args = parser.parse_args(argv)
    if (args.observed_size is None) != (args.observed_logN is None):
        parser.error("--observed-size ve --observed-logN birlikte verilmeli.")
    if args.observed_size is not None and args.F_max is None:
        parser.error("Forecast için --F-max verilmeli.")
    return args


def main(argv=None):
    args = parse_args(argv)
    row = {
        "D_mm": args.D,
        "W_over_D": args.W_over_D,
        "e_over_D": args.e_over_D,
        "n_plies": args.n_plies,
        "frac_45": args.frac_45,
    }
    if args.F_max is not None:
        row["growth_F_max_N"] = args.F_max
    if args.load_ratio is not None:
        row["growth_load_ratio"] = args.load_ratio
    frame = pd.DataFrame([row])
    bundle = load_model()

    regime = "shear (frac_45 = 0)" if args.frac_45 == 0 else "transverse (frac_45 > 0)"
    print(f"Lug rejim tahmini: {regime}")
    fc = predict_first_crack(bundle, frame).iloc[0]
    print("\nİlk iplik çatlağı pim kuvveti [N]:")
    for label, col in zip(("statik", "10^3 çevrim", "10^6 çevrim"), FIRST_CRACK_TARGETS):
        print(f"  {label:14s} {fc[col]:8.1f} N")

    if args.load_ratio is not None or args.F_max is not None:
        input_set = "geometry_ratio" if args.load_ratio is not None else "geometry_load"
        gc = predict_growth_curve(bundle, frame, input_set).iloc[0]
        print(f"\nÇatlak büyüme eğrisi (input: {input_set}, R = 0.1):")
        labels = ("ilk çatlak", *(f"%{s:g} iplik hacmi" for s in CRACK_SIZES_PCT))
        for label, col in zip(labels, GROWTH_CURVE_COLUMNS):
            print(f"  {label:18s} log10 N = {gc[col]:5.2f}   (~{10 ** gc[col]:,.0f} çevrim)")

    if args.load_ratio is not None:
        st = predict_stiffness(bundle, frame).iloc[0]
        print("\nRijitlik oranı tahmini (E / E0):")
        for size, col in zip(CRACK_SIZES_PCT, STIFFNESS_COLUMNS):
            print(f"  %{size:<4g} çatlak -> E/E0 = {st[col]:.4f}  (kayıp: %{100.0 * (1.0 - st[col]):.2f})")

    if args.observed_size is not None:
        frame[growth_logn_col(args.observed_size)] = args.observed_logN
        print(f"\nForecast (%{args.observed_size:g} boyutu log10 N = {args.observed_logN:.2f} gözlemlendi):")
        for target in CRACK_SIZES_PCT:
            if target > args.observed_size:
                pred = predict_forecast(bundle, frame, args.observed_size, target)[0]
                print(f"  %{target:<4g} boyutuna  log10 N = {pred:5.2f}   (~{10 ** pred:,.0f} çevrim)")

    print("\nNot: Tahminler sağlayıcının makro+meso simülasyonunun ML kopyasıdır; deneyle doğrulanmadı.")


if __name__ == "__main__":
    main()
