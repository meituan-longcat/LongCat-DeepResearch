import unittest

from longcat_deepresearch.integrity import (
    _http_literals,
    _patch_regression_errors,
    _planning_semantic_regression_errors,
)


class SourceUrlTests(unittest.TestCase):
    def test_changed_disambiguator_is_a_different_source(self):
        first = "https://example.org/wiki/Mercury_(planet)"
        second = "https://example.org/wiki/Mercury_(element)"
        before, after = f"[source]({first})", f"[source]({second})"
        planning = _planning_semantic_regression_errors(before, after)
        self.assertIn(f"lossless planning guard lost URL: {first}", planning)
        editing = _patch_regression_errors(before, after, "", "")
        self.assertTrue(any(first in error for error in editing))
        self.assertTrue(any(second in error for error in editing))

    def test_balanced_path_and_query_exclude_surrounding_punctuation(self):
        url = "https://example.org/a(b(c)d)/more?q=(value)#end"
        self.assertEqual(_http_literals(f"({url}). Also [source]({url})"), [url])

    def test_adjacent_parenthesized_sources_are_both_kept(self):
        first = "https://example.org/a"
        second = "https://example.org/b"
        self.assertEqual(_http_literals(f"({first}),({second})"), [first, second])
        self.assertEqual(_http_literals(f"{first}(unfinished"), [first])

    def test_plain_urls_keep_their_original_boundaries(self):
        first = "https://example.org/a"
        second = "https://example.org/b"
        self.assertEqual(_http_literals(f"[A]({first}) and {second}."), [first, second])
