import unittest

from longcat_deepresearch.integrity import (
    _authorized_table_removal_text,
    _markdown_table_count,
    _patch_regression_errors,
    _table_fact_literals,
)


class TableGuardTests(unittest.TestCase):
    table = "Product | Status\n:--- | ---:\nAlpha | Pending\nBeta | Released"
    bordered = "\n".join(f"| {line} |" for line in table.splitlines())

    def test_changing_outer_pipes_is_formatting_only(self):
        for before, after in [(self.table, self.bordered), (self.bordered, self.table)]:
            with self.subTest(before=before):
                self.assertEqual(
                    _patch_regression_errors(before, after, "#### Presentation\nUse a table", ""),
                    [],
                )

    def test_borderless_table_protects_facts_and_headers(self):
        self.assertEqual(_table_fact_literals(self.table), _table_fact_literals(self.bordered))
        changed = self.table.replace("Status", "Notes").replace("Beta | Released", "Beta | Unknown")
        errors = _patch_regression_errors(self.table, changed, "", "")
        self.assertTrue(any("header" in error for error in errors))
        self.assertIn("table fact was lost: released", errors)

    def test_delete_column_uses_the_same_cells_for_both_forms(self):
        directive = "- DELETE: Status column"
        actual = _authorized_table_removal_text(self.table, directive)
        self.assertEqual(actual, _authorized_table_removal_text(self.bordered, directive))
        self.assertIn("Pending", actual)
        self.assertNotIn("Alpha", actual)

    def test_escaped_pipe_keeps_the_following_column_aligned(self):
        table = "Product | Status\n--- | ---\nA\\|B | Pending"
        cells = _authorized_table_removal_text(table, "- DELETE: Status column")
        self.assertEqual(cells.splitlines(), ["Status", "Pending"])

    def test_separator_without_header_is_not_a_table(self):
        self.assertEqual(_markdown_table_count("Some prose\n--- | ---"), 0)
