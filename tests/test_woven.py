"""Örgü veri kapsamı, eğitim/test ayrımı, eksen dönüşümleri ve kayıtlı modeller."""

import unittest

import numpy as np
import pandas as pd

from feng497.woven import (
    DATA_FILE, INPUT_COLUMNS, SPLIT_FILE, load_cells, make_features, make_split, validate_inputs,
)
from feng497.woven_field import (
    FIELD_MODEL_FILE, GRID, MATRIX, WARP, WEFT, eyy_from_exx, fatigue_strengths, first_crack_loads,
    rotate_to_y, rotation_matrices, to_global, to_local, yarn_measures,
)


class WovenDataTests(unittest.TestCase):
    def test_split_is_reproducible_and_80_20(self):
        cells = pd.read_csv(DATA_FILE)
        stored = pd.read_csv(SPLIT_FILE)
        pd.testing.assert_frame_equal(make_split(cells), stored)
        self.assertEqual(stored["split"].value_counts().to_dict(), {"train": 800, "test": 200})

    def test_features_use_only_the_four_geometry_inputs(self):
        cells = load_cells()
        contaminated = cells.copy()
        for column in contaminated.columns.difference(list(INPUT_COLUMNS)):
            contaminated[column] = 999999
        pd.testing.assert_frame_equal(make_features(cells), make_features(contaminated))
        self.assertEqual(make_features(cells).columns.tolist(), list(INPUT_COLUMNS))

    def test_inputs_outside_the_sampled_range_are_rejected(self):
        good = {"w_over_s": 0.9, "T_mm": 0.24, "tm_mm": 0.014, "power": 0.7}
        validate_inputs(pd.DataFrame([good]))
        for column, value in (("w_over_s", 1.0), ("T_mm", 0.3), ("tm_mm", 0.0), ("power", np.nan)):
            with self.subTest(column=column), self.assertRaises(ValueError):
                validate_inputs(pd.DataFrame([{**good, column: value}]))

    def test_balanced_weave_gives_identical_x_and_y_results(self):
        cells = load_cells()
        ratio = cells["crack_1pct_vol_x_static_MPa"] / cells["crack_1pct_vol_y_static_MPa"]
        self.assertLess((ratio - 1).abs().max(), 0.003)


class WovenFieldMathTests(unittest.TestCase):
    def test_four_quarter_turns_return_the_original_field(self):
        field = np.random.default_rng(0).normal(size=GRID)
        turned = field
        for _ in range(4):
            turned = rotate_to_y(turned)
        np.testing.assert_array_equal(turned, field)

    def test_local_and_global_axes_are_inverse_and_rotations_orthonormal(self):
        rng = np.random.default_rng(1)
        family = rng.choice([MATRIX, WARP, WEFT], size=500)
        tilt = rng.uniform(-5.25, 5.25, size=500)
        rotation = rotation_matrices(family, tilt)
        np.testing.assert_allclose(np.einsum("nij,nkj->nik", rotation, rotation),
                                   np.broadcast_to(np.eye(3), rotation.shape), atol=1e-12)
        stress = rng.normal(size=(6, 500))
        np.testing.assert_allclose(to_global(to_local(stress, rotation), rotation), stress, atol=1e-12)
        # Çözgüde fiber x yönündedir: eğim sıfırsa s11 = sx; atkıda s11 = sy.
        flat = rotation_matrices(np.array([WARP, WEFT]), np.zeros(2))
        local = to_local(np.array([[10.0, 10.0], [3.0, 3.0], [0, 0], [0, 0], [0, 0], [0, 0]]), flat)
        np.testing.assert_allclose(local[0], [10.0, 3.0])

    def test_eyy_symmetry_swaps_normal_stresses(self):
        exx = np.zeros((6, *GRID))
        exx[0] = np.random.default_rng(2).normal(size=GRID)
        eyy = eyy_from_exx(exx)
        np.testing.assert_allclose(eyy[1], rotate_to_y(exx[0]))
        self.assertEqual(np.abs(eyy[0]).max(), 0.0)

    def test_fatigue_strengths_decrease_with_cycles(self):
        strengths = fatigue_strengths()
        self.assertEqual(strengths["static"], [1500.0, 900.0, 27.0, 200.0, 80.0])
        for k in range(5):
            self.assertGreater(strengths["static"][k], strengths["1e3"][k])
            self.assertGreater(strengths["1e3"][k], strengths["1e6"][k])

    def test_uniform_transverse_stress_cracks_at_yt(self):
        # Birim yükte her iplik elemanında sigma_T = 2 MPa ise ilk çatlak YT / 2'de olur.
        local = np.zeros((3, 6, *GRID))
        local[0, 1] = 2.0
        family = np.full(GRID, WARP, dtype=np.int8)
        stiffness = np.eye(3)  # GPa: 1 MPa makro gerilme -> 1e-3 şekil değiştirme (birim yük)
        loads = first_crack_loads(local, family, np.ones(GRID), stiffness, fatigue_strengths())
        self.assertAlmostEqual(loads["first_crack_x_static_MPa"], 27.0 / 2.0)
        self.assertAlmostEqual(loads["crack_1pct_vol_x_static_MPa"], 27.0 / 2.0)
        _, sigma_t, _ = yarn_measures(np.array([[1.0], [-3.0], [2.0], [0.0], [0.0], [0.0]]))
        self.assertEqual(sigma_t[0], -3.0)


class SavedWovenModelTests(unittest.TestCase):
    def test_saved_scalar_model_reproduces_reported_test_predictions(self):
        from feng497.predict_woven import load_model
        from feng497.train_woven import predict_bundle
        from feng497.woven import REPORTS_DIR

        cells = load_cells()
        test = cells.loc[cells["split"] == "test"].reset_index(drop=True)
        predicted = predict_bundle(load_model(), test)
        reported = pd.read_csv(REPORTS_DIR / "test_predictions.csv")
        for target in ("Gxy_GPa", "crack_1pct_vol_x_static_MPa", "crack_1pct_vol_shear_1e6_MPa"):
            rows = reported.loc[reported["hedef"] == target].set_index("case").loc[test["case"]]
            np.testing.assert_allclose(predicted[target], rows["tahmin"], rtol=1e-10)

    @unittest.skipUnless(FIELD_MODEL_FILE.is_file(), "gerilme alanı modeli yerelde eğitilmemiş")
    def test_field_model_predicts_a_complete_cell(self):
        from feng497.predict_woven_field import load_field_model
        from feng497.woven_field import predict_fields

        cell = pd.DataFrame([{"w_over_s": 0.92, "T_mm": 0.24, "tm_mm": 0.014, "power": 0.75}])
        fields = predict_fields(load_field_model(), make_features(cell))
        self.assertEqual(fields["stress"].shape, (1, 3, 6, *GRID))
        self.assertTrue(np.isfinite(fields["stress"]).all())
        self.assertGreater(fields["C_GPa"][0, 0, 0], 40.0)


if __name__ == "__main__":
    unittest.main()
