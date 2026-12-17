"""Study A'nın geometri girdileri ve eksik simülasyonlarla eğri tahmini."""

import unittest

import numpy as np

from feng497.studya import StudyACase, fit, geometry_features, predict


class StudyATests(unittest.TestCase):
    def test_early_stop_is_not_extrapolated_or_treated_as_zero(self):
        features = np.zeros(4)
        early = StudyACase(1, features, np.array([0.02, 0.40]), np.array([0.0, 2.0]), False)
        full = StudyACase(2, features, np.array([0.02, 0.40, 0.90]), np.array([0.0, 4.0, 8.0]), True)
        expected = np.array([0.0, 3.0, 6.0, 8.0])
        for bandwidth in (1.0, None):
            values, support = predict(fit([early, full], bandwidth), features, [0.02, 0.4, 0.65, 0.9])
            np.testing.assert_allclose(values, expected)
            np.testing.assert_array_equal(support, [2, 2, 1, 1])
        with self.assertRaisesRegex(ValueError, "eğitim simülasyonu yok"):
            predict(fit([early], 1.0), features, [0.65])

    def test_geometry_features_do_not_depend_on_numbering_of_fibres(self):
        centres = np.array([(x, y) for x in (2, 8, 14, 20) for y in (2, 8, 14, 20)])
        data = {"C": centres, "flaw": np.array([23.5, 2, 7, 2.5]), "Lx": 24, "Ly": 24, "r": 2}
        expected = geometry_features(data)
        data["C"] = centres[::-1]
        np.testing.assert_allclose(geometry_features(data), expected)
        self.assertAlmostEqual(expected[0], 0.5)
