"""LugCrackGrowth veri doğrulaması, fizik kuralları ve kayıtlı model regresyon testleri."""

import unittest

import numpy as np
import pandas as pd

from feng497.lug import (
    FIRST_CRACK_TARGETS,
    GROWTH_CURVE_COLUMNS,
    REPORTS_DIR,
    STIFFNESS_COLUMNS,
    check_regime_consistency,
    load_results,
    load_split,
    make_design_features,
    make_growth_features,
)


class LugDataTests(unittest.TestCase):
    def test_dataset_and_stratified_split(self):
        df = load_results()
        self.assertEqual(len(df), 300)
        check_regime_consistency(df)
        merged = load_split(df)
        self.assertEqual(merged["role"].value_counts().to_dict(), {"train": 240, "test": 60})
        # Rejim dağılımı her iki grupta da korunmalı (75 shear -> 60 train / 15 test)
        counts = merged.groupby(["role", "driver_static"]).size().to_dict()
        self.assertEqual(counts[("test", "shear")], 15)
        self.assertEqual(counts[("test", "transverse")], 45)
        # Büyüme eğrileri sansürsüz satırlarda azalmayan olmalı
        ok = merged["growth_logN_2"].notna().to_numpy()
        curves = merged.loc[ok, list(GROWTH_CURVE_COLUMNS)].to_numpy(dtype=float)
        self.assertTrue((np.diff(curves, axis=1) >= -1e-9).all())

    def test_features_do_not_leak_targets_and_validate_bounds(self):
        df = load_results().head(10).copy()
        contaminated = df.copy()
        for col in (*FIRST_CRACK_TARGETS, *GROWTH_CURVE_COLUMNS, *STIFFNESS_COLUMNS):
            contaminated[col] = 0.0
        pd.testing.assert_frame_equal(make_design_features(df), make_design_features(contaminated))
        pd.testing.assert_frame_equal(
            make_growth_features(df, "geometry_load"),
            make_growth_features(contaminated, "geometry_load"),
        )
        self.assertNotIn("growth_load_ratio", make_growth_features(df, "geometry_load").columns)
        with self.assertRaises(ValueError):
            make_design_features(df.assign(D_mm=20.0))
        with self.assertRaises(ValueError):
            make_growth_features(df.assign(growth_load_ratio=0.99), "geometry_ratio")


class SavedLugModelTests(unittest.TestCase):
    def test_saved_model_reproduces_reported_test_predictions(self):
        from feng497.predict_lug import load_model
        from feng497.train_lug import predict_first_crack, predict_growth_curve, predict_stiffness

        merged = load_split()
        test = merged.loc[merged["role"] == "test"].reset_index(drop=True)
        reported = pd.read_csv(REPORTS_DIR / "test_predictions.csv").set_index("case_id").loc[test["case_id"]]
        bundle = load_model()

        fc = predict_first_crack(bundle, test)
        for target in FIRST_CRACK_TARGETS:
            np.testing.assert_allclose(fc[target], reported[f"pred_{target}"], rtol=1e-9)

        for input_set in ("geometry_load", "geometry_ratio"):
            gc = predict_growth_curve(bundle, test, input_set)
            for col in GROWTH_CURVE_COLUMNS:
                np.testing.assert_allclose(gc[col], reported[f"pred_{input_set}_{col}"], rtol=1e-9)
            self.assertTrue((np.diff(gc.to_numpy(), axis=1) >= -1e-12).all())

        st = predict_stiffness(bundle, test)
        for col in STIFFNESS_COLUMNS:
            np.testing.assert_allclose(st[col], reported[f"pred_{col}"], rtol=1e-9)
        self.assertTrue((np.diff(st.to_numpy(), axis=1) <= 1e-12).all())

    def test_forecast_never_goes_back_in_time(self):
        from feng497.predict_lug import load_model
        from feng497.train_lug import predict_forecast

        df = load_results().head(20)
        bundle = load_model()
        pred = predict_forecast(bundle, df, 0.5, 2.0)
        self.assertTrue((pred >= df["growth_logN_0.5"].to_numpy(dtype=float)).all())


if __name__ == "__main__":
    unittest.main()
