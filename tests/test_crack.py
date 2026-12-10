"""Crack dataset tabloları, growth curve hesabı, fizik kuralları ve kayıtlı modeller."""

import unittest

import numpy as np
import pandas as pd

from feng497.crack import (
    CURVE_COLUMNS, LOG_N_GRID, NO_FAILURE_LOG_N, RESIN, SN_TABLE, WEFT, growth_curve, load_curves, load_runs,
    make_features, yarn_stress_measures,
)


class CrackDataTests(unittest.TestCase):
    def test_split_matches_provider_and_curves_are_consistent(self):
        cells = load_curves()
        self.assertEqual(cells["role"].value_counts().to_dict(), {"train": 150, "test": 40})
        np.testing.assert_allclose(cells["logN_0.25pct"], cells["logN_025"], atol=1e-4)
        np.testing.assert_allclose(cells["logN_0.5pct"], cells["logN_05"], atol=1e-4)
        ok = cells["logN_1"].notna()
        np.testing.assert_allclose(cells.loc[ok, "logN_1pct"], cells.loc[ok, "logN_1"], atol=1e-4)
        curves = cells[list(CURVE_COLUMNS)].to_numpy()
        self.assertTrue((np.diff(curves[ok.to_numpy()], axis=1) >= -1e-9).all())

    def test_features_use_only_inputs(self):
        runs = load_runs()
        contaminated = runs.copy()
        contaminated["logN_1"] = 0.0
        contaminated["first_crack_logN"] = 0.0
        pd.testing.assert_frame_equal(make_features(runs, "geometry"), make_features(contaminated, "geometry"))
        self.assertNotIn("ratio", make_features(runs, "geometry").columns)
        with self.assertRaises(ValueError):
            make_features(runs.assign(Smax_MPa=200.0), "geometry")


class CrackPhysicsTests(unittest.TestCase):
    def test_growth_curve_from_crack_times(self):
        family = np.array([WEFT] * 4 + [RESIN])
        volume = np.array([1.0, 1.0, 1.0, 97.0, 50.0])  # iplik hacmi 100
        crack_log_n = np.array([2.0, 3.0, np.nan, np.nan, np.nan])
        curve = growth_curve(crack_log_n, family, volume)
        self.assertEqual(curve[0], 2.0)               # ilk çatlak
        self.assertEqual(curve[1:4], [2.0, 2.0, 2.0])  # %1'lik ilk element %0.1–0.5'i geçer
        self.assertEqual(curve[4], 2.0)
        self.assertEqual(curve[5], 2.0)

    def test_transverse_stress_in_weft_yarn_is_global_sx(self):
        stress = np.array([[10.0, 0, 0, 0, 0, 0]])
        s11, t_plus, _, tau_l = yarn_stress_measures(stress, np.array([WEFT]), np.zeros(1))
        self.assertAlmostEqual(s11[0], 0.0)
        self.assertAlmostEqual(t_plus[0], 10.0)
        self.assertAlmostEqual(tau_l[0], 0.0)

    def test_sn_table_and_grid(self):
        self.assertEqual(LOG_N_GRID[0], 0.0)
        self.assertEqual(LOG_N_GRID[-1], 9.0)
        self.assertTrue((np.diff(SN_TABLE[:, 1:], axis=0) <= 0).all())
        self.assertGreater(NO_FAILURE_LOG_N, 9.0)


class SavedCrackModelTests(unittest.TestCase):
    def test_saved_model_reproduces_reported_test_predictions(self):
        from feng497.predict_crack import load_model
        from feng497.train_crack import REPORTS_DIR, predict_curve

        cells = load_curves()
        test = cells.loc[cells["role"] == "test"].reset_index(drop=True)
        reported = pd.read_csv(REPORTS_DIR / "test_predictions.csv")
        bundle = load_model()
        for input_set in ("geometry", "geometry_ratio"):
            predicted = predict_curve(bundle, test, input_set)
            rows = reported.loc[(reported["input_set"] == input_set) & (reported["target"] == "logN_1pct")]
            np.testing.assert_allclose(predicted["logN_1pct"], rows.set_index("job").loc[test["job"], "predicted"],
                                       rtol=1e-10)

    def test_forecast_never_goes_back_in_time(self):
        from feng497.predict_crack import load_model
        from feng497.train_crack import predict_forecast

        cells = load_curves()
        bundle = load_model()
        value = predict_forecast(bundle, cells.head(20), 0.5, 1.0)
        self.assertTrue((value >= cells.head(20)["logN_0.5pct"].to_numpy()).all())


if __name__ == "__main__":
    unittest.main()
