import unittest

import numpy as np

from evaluation.attribute_consistency.evaluate_attribute_consistency import (
    compute_fracture_parameters,
    direction_error_deg,
    direction_octant,
    prompt_direction_targets,
    round_angle_to_5_deg,
    prompt_dip_angle_target,
)
from pipeline_core.utils.fracture_attrs import analyze_pixel_fracture_parameters


class AttributeConsistencyParameterTests(unittest.TestCase):
    def test_round_angle_to_nearest_five(self) -> None:
        self.assertEqual(round_angle_to_5_deg(2.49), 0.0)
        self.assertEqual(round_angle_to_5_deg(2.5), 5.0)
        self.assertEqual(round_angle_to_5_deg(47.6), 50.0)

    def test_direction_uses_circular_error_and_dataset_octants(self) -> None:
        self.assertEqual(direction_error_deg(350.0, 10.0), 20.0)
        self.assertEqual(direction_octant(0.0), "N")
        self.assertEqual(direction_octant(359.0), "N")
        self.assertEqual(direction_octant(45.0), "NE")

    def test_prompt_direction_does_not_confuse_dip_angle_with_azimuth(self) -> None:
        self.assertEqual(
            prompt_direction_targets(
                "A fracture dipping toward the southwest with a dip angle of around 40 degrees."
            ),
            (None, "SW"),
        )
        self.assertEqual(
            prompt_direction_targets(
                "A fracture dipping northeast with an azimuth of around 25 degrees."
            ),
            (25.0, "NE"),
        )
        self.assertEqual(
            prompt_dip_angle_target(
                "A fracture with a dip angle of around 40 degrees and an azimuth of 245 degrees."
            ),
            40.0,
        )
        self.assertIsNone(prompt_dip_angle_target("A fracture with an azimuth of 245 degrees."))

    def test_geometry_matches_dataset_analysis(self) -> None:
        mask = np.zeros((48, 64), dtype=np.uint8)
        mask[20:25, 3:61] = 1
        gray = np.full(mask.shape, 127, dtype=np.uint8)

        expected = analyze_pixel_fracture_parameters(mask)
        actual = compute_fracture_parameters(gray, mask)

        for key in (
            "apparent_dip_px_deg",
            "normal_mean_width_px",
            "fitted_curve_length_px",
            "area_px",
        ):
            self.assertEqual(actual[key], expected[key])
        self.assertEqual(actual["fit_angle_deg"], expected["apparent_dip_px_deg"])
        self.assertEqual(actual["fracture_aperture_px"], expected["normal_mean_width_px"])
        self.assertEqual(actual["centerline_length_px"], expected["fitted_curve_length_px"])


if __name__ == "__main__":
    unittest.main()
