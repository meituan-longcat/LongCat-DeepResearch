from __future__ import annotations

import json
import unittest

from longcat_deepresearch.config import STANDARD_CONFIG
from longcat_deepresearch.editorial import _accept_patch_transactions
from longcat_deepresearch.models import SectionSpec
from longcat_deepresearch.policy import harness_config


SOURCE = "[source](https://example.org/measurement)"


class NumericSignTransactionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.expected = SectionSpec(
            "S1.1", "Conditions", "### S1.1｜Conditions\n", heading_level=3
        )
        self.config = STANDARD_CONFIG.variant(
            name="lossless-numeric-sign-tests", integrity_policy="lossless"
        )

    @staticmethod
    def section(*bodies: str) -> str:
        body = "\n\n".join(f"{item} {SOURCE}" for item in bodies)
        return f"### S1.1｜Conditions\n\n{body}\n"

    def apply(
        self,
        before: str,
        replacements: list[tuple[str, str, str]],
        *,
        directives: str = "",
        allowed_source: str = "",
    ):
        payload = {
            "transactions": [
                {
                    "id": transaction_id,
                    "op": "replace",
                    "targets": [block_id],
                    "content": f"{body} {SOURCE}",
                }
                for transaction_id, block_id, body in replacements
            ]
        }
        raw = f"<!-- PATCHES -->\n{json.dumps(payload, ensure_ascii=False)}\n<!-- END PATCHES -->"
        with harness_config(self.config):
            return _accept_patch_transactions(
                before, raw, self.expected, directives, allowed_source
            )

    def assert_rejected(self, before_body: str, after_body: str, **kwargs: str) -> None:
        before = self.section(before_body)
        result, accepted, rejected = self.apply(
            before, [("T1", "B0001", after_body)], **kwargs
        )
        self.assertEqual(result, before)
        self.assertEqual(accepted, [])
        self.assertEqual(set(rejected), {"T1"})
        self.assertTrue(any("numeric fact" in error for error in rejected["T1"]), rejected)

    def assert_accepted(self, before_body: str, after_body: str, **kwargs: str) -> None:
        result, accepted, rejected = self.apply(
            self.section(before_body), [("T1", "B0001", after_body)], **kwargs
        )
        self.assertEqual(result, self.section(after_body))
        self.assertEqual([transaction.transaction_id for transaction in accepted], ["T1"])
        self.assertEqual(rejected, {})

    def test_negative_celsius_becoming_positive_preserves_the_original(self) -> None:
        self.assert_rejected(
            "The measured temperature is -5.0°C.",
            "The measured temperature is +5.0°C.",
        )

    def test_positive_celsius_becoming_negative_preserves_the_original(self) -> None:
        self.assert_rejected(
            "The measured temperature is +5.0°C.",
            "The measured temperature is -5.0°C.",
        )

    def test_negative_decimal_losing_its_sign_preserves_the_original(self) -> None:
        self.assert_rejected("The change is -2.5.", "The change is 2.5.")

    def test_unicode_negative_celsius_becoming_positive_preserves_the_original(self) -> None:
        self.assert_rejected(
            "The measured temperature is −5.0°C.",
            "The measured temperature is +5.0°C.",
        )

    def test_negative_scientific_notation_losing_sign_preserves_the_original(self) -> None:
        self.assert_rejected(
            "The measured velocity is -1e-3m/s.",
            "The measured velocity is 1e-3m/s.",
        )

    def test_negative_comma_decimal_losing_sign_preserves_the_original(self) -> None:
        self.assert_rejected(
            "The measured temperature is -5,0°C.",
            "The measured temperature is 5,0°C.",
        )

    def test_another_block_cannot_authorize_importing_a_negative_fact(self) -> None:
        before = self.section(
            "The measured temperature is 5.0°C.",
            "A different sensor measured -5.0°C.",
        )
        result, accepted, rejected = self.apply(
            before, [("T1", "B0001", "The measured temperature is -5.0°C.")]
        )
        self.assertEqual(result, before)
        self.assertEqual(accepted, [])
        self.assertTrue(any("numeric fact" in error for error in rejected["T1"]), rejected)

    def test_another_block_cannot_authorize_importing_a_positive_fact(self) -> None:
        before = self.section(
            "The measured temperature is -5.0°C.",
            "A different sensor measured 5.0°C.",
        )
        result, accepted, rejected = self.apply(
            before, [("T1", "B0001", "The measured temperature is 5.0°C.")]
        )
        self.assertEqual(result, before)
        self.assertEqual(accepted, [])
        self.assertTrue(any("numeric fact" in error for error in rejected["T1"]), rejected)

    def test_matching_negative_fact_is_accepted(self) -> None:
        self.assert_accepted(
            "The measured temperature is -5.0°C.",
            "A temperature of -5.0°C was measured.",
        )

    def test_equivalent_minus_glyph_is_accepted(self) -> None:
        self.assert_accepted(
            "The measured temperature is -5.0°C.",
            "The measured temperature is −5.0°C.",
        )

    def test_unary_plus_does_not_change_positive_meaning(self) -> None:
        self.assert_accepted(
            "The measured temperature is +5.0°C.",
            "The measured temperature is 5.0°C.",
        )

    def test_year_currency_and_positive_range_are_preserved(self) -> None:
        self.assert_accepted(
            "In 2026, a $12.50 measurement covered 5–10°C.",
            "A $12.50 measurement in 2026 covered 5-10°C.",
        )

    def test_supplied_evidence_can_add_a_new_fact(self) -> None:
        self.assert_accepted(
            "The temperature is -5.0°C.",
            "The temperature is -5.0°C; calibration was at 7.0°C.",
            allowed_source="Calibration was performed at 7.0°C.",
        )

    def test_exact_delete_can_remove_the_negative_fact(self) -> None:
        self.assert_accepted(
            "The temperature is -5.0°C; the recorder remained operational.",
            "The recorder remained operational.",
            directives="- DELETE: the -5.0°C temperature measurement",
        )

    def test_unrelated_delete_does_not_authorize_sign_change(self) -> None:
        self.assert_rejected(
            "The temperature is -5.0°C.",
            "The temperature is +5.0°C.",
            directives="- DELETE: the 7.0°C calibration measurement",
        )

    def test_exact_delete_and_evidence_can_authorize_a_correction(self) -> None:
        self.assert_accepted(
            "The temperature is -5.0°C.",
            "The temperature is +5.0°C.",
            directives="- DELETE: the -5.0°C temperature measurement",
            allowed_source="The corrected temperature is +5.0°C.",
        )

    def test_valid_independent_transaction_survives_rejected_sign_change(self) -> None:
        before = self.section(
            "The measured temperature is -5.0°C.", "The measured distance is 1.0m."
        )
        result, accepted, rejected = self.apply(
            before,
            [
                ("T1", "B0001", "The measured temperature is +5.0°C."),
                ("T2", "B0002", "A distance of 1.0m was measured."),
            ],
        )
        self.assertEqual(
            result,
            self.section(
                "The measured temperature is -5.0°C.", "A distance of 1.0m was measured."
            ),
        )
        self.assertEqual([transaction.transaction_id for transaction in accepted], ["T2"])
        self.assertEqual(set(rejected), {"T1"})


if __name__ == "__main__":
    unittest.main()
