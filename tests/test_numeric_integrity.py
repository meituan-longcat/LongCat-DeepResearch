import unittest

from longcat_deepresearch.integrity import (
    _patch_regression_errors,
    _planning_semantic_regression_errors,
)


class NumericIntegrityTest(unittest.TestCase):
    def test_other_measurements_do_not_preserve_a_missing_fact(self):
        for missing, remaining in [("5%", "15%"), ("2.5 kg", "12.5 kg"), ("2 ms", "22 ms")]:
            with self.subTest(missing=missing):
                before = f"First: {missing}. Second: {remaining}."
                after = f"First: {remaining}. Second: {remaining}."
                planning = _planning_semantic_regression_errors(before, after)
                editing = _patch_regression_errors(before, after, "", "")
                self.assertTrue(any("lost numeric fact" in error for error in planning))
                self.assertTrue(any("numeric fact or unit was lost" in error for error in editing))

    def test_delete_directive_only_covers_the_named_number(self):
        before = "The samples changed by 5% and 15%."
        after = "The samples changed."
        errors = _patch_regression_errors(before, after, "", "- DELETE: 15%")
        self.assertIn("numeric fact or unit was lost: 5%", errors)
        self.assertNotIn("numeric fact or unit was lost: 15%", errors)

    def test_equivalent_unit_spacing_can_move(self):
        before = "First 5%, then 12.5 kg."
        after = "Measured 12.5kg and 5 %."
        self.assertEqual(_planning_semantic_regression_errors(before, after), [])
        self.assertEqual(_patch_regression_errors(before, after, "", ""), [])
