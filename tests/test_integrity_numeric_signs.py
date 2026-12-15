from __future__ import annotations

import unittest

from longcat_deepresearch.config import STANDARD_CONFIG
from longcat_deepresearch.editorial import _validate_patched_section
from longcat_deepresearch.models import SectionSpec
from longcat_deepresearch.policy import harness_config


SOURCE = "[source](https://example.org/measurement)"


class NumericSignValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.expected = SectionSpec(
            "S1.1", "Conditions", "### S1.1｜Conditions\n", heading_level=3
        )
        self.config = STANDARD_CONFIG.variant(
            name="lossless-numeric-sign-tests", integrity_policy="lossless"
        )

    @staticmethod
    def section(body: str) -> str:
        return f"### S1.1｜Conditions\n\n{body} {SOURCE}\n"

    def errors(
        self,
        before: str,
        after: str,
        *,
        directives: str = "",
        allowed_source: str = "",
    ) -> list[str]:
        with harness_config(self.config):
            return _validate_patched_section(
                self.section(before),
                self.section(after),
                self.expected,
                directives,
                allowed_source,
            )

    def assert_numeric_rejection(self, before: str, after: str, **kwargs: str) -> None:
        errors = self.errors(before, after, **kwargs)
        self.assertTrue(any("numeric fact" in error for error in errors), errors)

    def test_negative_celsius_becoming_positive_is_rejected(self) -> None:
        self.assert_numeric_rejection(
            "The measured temperature is -5.0°C.",
            "The measured temperature is +5.0°C.",
        )

    def test_positive_celsius_becoming_negative_is_rejected(self) -> None:
        self.assert_numeric_rejection(
            "The measured temperature is +5.0°C.",
            "The measured temperature is -5.0°C.",
        )

    def test_negative_decimal_losing_its_sign_is_rejected(self) -> None:
        self.assert_numeric_rejection("The change is -2.5.", "The change is 2.5.")

    def test_unicode_minus_becoming_positive_is_rejected(self) -> None:
        self.assert_numeric_rejection(
            "The measured temperature is −5.0°C.",
            "The measured temperature is +5.0°C.",
        )

    def test_negative_scientific_notation_losing_its_sign_is_rejected(self) -> None:
        self.assert_numeric_rejection(
            "The measured velocity is -1e-3m/s.",
            "The measured velocity is 1e-3m/s.",
        )

    def test_negative_comma_decimal_losing_its_sign_is_rejected(self) -> None:
        self.assert_numeric_rejection(
            "The measured temperature is -5,0°C.",
            "The measured temperature is 5,0°C.",
        )

    def test_negative_integer_with_celsius_unit_losing_sign_is_rejected(self) -> None:
        self.assert_numeric_rejection(
            "The measured temperature is -5℃.",
            "The measured temperature is 5℃.",
        )

    def test_matching_negative_fact_can_be_reworded(self) -> None:
        self.assertEqual(
            self.errors(
                "The measured temperature is -5.0°C.",
                "A temperature of -5.0°C was measured.",
            ),
            [],
        )

    def test_equivalent_ascii_and_unicode_minus_are_preserved(self) -> None:
        self.assertEqual(
            self.errors(
                "The measured temperature is -5.0°C.",
                "The measured temperature is −5.0°C.",
            ),
            [],
        )

    def test_explicit_unary_plus_and_unsigned_positive_are_equivalent(self) -> None:
        self.assertEqual(
            self.errors(
                "The measured temperature is +5.0°C.",
                "The measured temperature is 5.0°C.",
            ),
            [],
        )

    def test_positive_range_and_dash_normalization_are_preserved(self) -> None:
        self.assertEqual(
            self.errors("The range is 5–10°C.", "The range is 5-10°C."), []
        )

    def test_matching_comparison_and_negative_unit_are_preserved(self) -> None:
        self.assertEqual(
            self.errors(
                "The temperature is < -5.0°C.",
                "A temperature < -5.0°C was measured.",
            ),
            [],
        )

    def test_matching_uncertainty_is_preserved(self) -> None:
        self.assertEqual(
            self.errors("The uncertainty is ±0.5°C.", "An uncertainty of ±0.5°C applies."),
            [],
        )

    def test_years_and_section_ids_keep_their_existing_behavior(self) -> None:
        self.assertEqual(
            self.errors(
                "The S1.1 observation was recorded in 2026.",
                "In 2026, the S1.1 observation was recorded.",
            ),
            [],
        )

    def test_currency_value_can_be_reworded(self) -> None:
        self.assertEqual(
            self.errors("The cost is $12.50.", "A cost of $12.50 was reported."), []
        )

    def test_markdown_list_marker_does_not_change_positive_value(self) -> None:
        self.assertEqual(self.errors("- 5.0°C", "The measured temperature is 5.0°C."), [])

    def test_supplied_evidence_can_add_a_new_numeric_fact(self) -> None:
        self.assertEqual(
            self.errors(
                "The temperature is -5.0°C.",
                "The temperature is -5.0°C; calibration was at 7.0°C.",
                allowed_source="Calibration was performed at 7.0°C.",
            ),
            [],
        )

    def test_exact_delete_can_remove_a_negative_fact(self) -> None:
        self.assertEqual(
            self.errors(
                "The temperature is -5.0°C; the recorder remained operational.",
                "The recorder remained operational.",
                directives="- DELETE: the -5.0°C temperature measurement",
            ),
            [],
        )

    def test_unrelated_delete_does_not_authorize_a_sign_change(self) -> None:
        self.assert_numeric_rejection(
            "The temperature is -5.0°C.",
            "The temperature is +5.0°C.",
            directives="- DELETE: the 7.0°C calibration measurement",
        )

    def test_exact_delete_and_supplied_evidence_can_authorize_a_correction(self) -> None:
        self.assertEqual(
            self.errors(
                "The temperature is -5.0°C.",
                "The temperature is +5.0°C.",
                directives="- DELETE: the -5.0°C temperature measurement",
                allowed_source="The corrected temperature is +5.0°C.",
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()
