import unittest

from langchain_core.documents import Document

from app.retrieval import (
    _strip_nul,
    ensemble_weights,
    estimate_tokens,
    find_manifest_entry,
    make_parents,
    public_http_url,
    resolve_upload,
    validate_upload,
)
from app.config import get_settings


class RagFoundationTests(unittest.TestCase):
    def test_nul_bytes_are_removed(self):
        self.assertEqual(_strip_nul("invoice\x00total"), "invoicetotal")

    def test_estimate_tokens(self):
        self.assertEqual(estimate_tokens("one two three"), 4)
        self.assertEqual(estimate_tokens(""), 0)

    def test_question_budget_threshold(self):
        self.assertGreater(estimate_tokens("word " * 400), get_settings().max_question_tokens)

    def test_weights_favor_keywords_when_the_question_has_a_digit(self):
        heavy, weights = ensemble_weights("What is error E405?")
        self.assertTrue(heavy)
        self.assertEqual(weights, [0.7, 0.3])

    def test_weights_favor_meaning_for_ordinary_language(self):
        heavy, weights = ensemble_weights("How does the hydraulic system work?")
        self.assertFalse(heavy)
        self.assertEqual(weights, [0.4, 0.6])

    def test_make_parents_keeps_markdown_python_and_text(self):
        docs = [
            Document(page_content="# Title\n\nA short manual section.", metadata={"source": "guide.md"}),
            Document(page_content="def ready():\n    return True\n", metadata={"source": "example.py"}),
            Document(page_content="Plain note about the press.", metadata={"source": "note.txt"}),
        ]
        parents = make_parents(docs)
        self.assertGreaterEqual(len(parents), 3)
        self.assertTrue(all(doc.page_content.strip() for doc in parents))

    def test_upload_rules(self):
        self.assertIsNone(validate_upload("manual.pdf", 100))
        self.assertIn("Unsupported", validate_upload("notes.docx", 100))
        self.assertIn("10 MB", validate_upload("manual.pdf", 11 * 1024 * 1024))

    def test_file_route_rejects_traversal(self):
        with self.assertRaises(ValueError):
            resolve_upload("../.env")
        with self.assertRaises(ValueError):
            resolve_upload("nested/file.txt")

    def test_manifest_skip(self):
        files = [{"file_hash": "abc", "filename": "a.txt"}]
        self.assertEqual(find_manifest_entry(files, "abc")["filename"], "a.txt")
        self.assertIsNone(find_manifest_entry(files, "missing"))

    def test_url_must_be_public_http(self):
        self.assertEqual(public_http_url("https://example.com/docs"), "https://example.com/docs")
        with self.assertRaises(ValueError):
            public_http_url("http://localhost/admin")
        with self.assertRaises(ValueError):
            public_http_url("file:///etc/passwd")


if __name__ == "__main__":
    unittest.main()
