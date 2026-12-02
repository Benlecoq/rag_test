import unittest

from langchain_core.documents import Document

from app.quality import apply_context, contextual_prefix, embedding_text, parse_relevance, route_retrieval
from app.retrieval import (
    CHILD_CHUNK_TOKENS,
    CHILD_OVERLAP_TOKENS,
    PARENT_CHUNK_TOKENS,
    PARENT_OVERLAP_TOKENS,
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
    def test_contextual_prefix_is_stored_with_the_chunk(self):
        seen = {}

        def complete(prompt):
            seen["prompt"] = prompt
            return "This passage is from the ACME annual report."

        prefix = contextual_prefix(
            "Revenue grew.",
            "ACME annual report. Revenue grew.",
            "ACME annual report",
            complete,
        )
        combined = apply_context("Revenue grew.", prefix)
        self.assertIn("Output ONLY the contextual prefix", seen["prompt"])
        self.assertIn("ACME annual report", seen["prompt"])
        self.assertIn("Revenue grew.", seen["prompt"])
        self.assertTrue(combined.startswith("This passage is from the ACME annual report."))
        self.assertIn("Revenue grew.", combined)

    def test_failed_context_call_keeps_the_raw_chunk(self):
        def complete(_prompt):
            raise RuntimeError("model down")

        prefix = contextual_prefix("Revenue grew.", "The full report.", "Report", complete)
        self.assertEqual(prefix, "")
        self.assertEqual(apply_context("Revenue grew.", prefix), "Revenue grew.")

    def test_overlap_stays_in_the_ten_to_twenty_percent_band(self):
        self.assertGreaterEqual(PARENT_OVERLAP_TOKENS / PARENT_CHUNK_TOKENS, 0.10)
        self.assertLessEqual(PARENT_OVERLAP_TOKENS / PARENT_CHUNK_TOKENS, 0.20)
        self.assertGreaterEqual(CHILD_OVERLAP_TOKENS / CHILD_CHUNK_TOKENS, 0.10)
        self.assertLessEqual(CHILD_OVERLAP_TOKENS / CHILD_CHUNK_TOKENS, 0.20)

    def test_child_embedding_uses_the_prefix_once(self):
        text = embedding_text(
            "report.pdf",
            "ACME annual report\nHe co-founded the company.",
            "He co-founded the company.",
            "This passage is from the ACME annual report.",
        )
        self.assertTrue(text.startswith("[From: report.pdf]"))
        self.assertIn("This passage is from the ACME annual report.", text)
        self.assertEqual(text.count("ACME annual report"), 1)
        self.assertIn("He co-founded the company.", text)

    def test_child_embedding_uses_a_free_header_without_a_prefix(self):
        text = embedding_text(
            "report.pdf",
            "ACME annual report\nHe co-founded the company.",
            "He co-founded the company.",
            "",
        )
        self.assertIn("[From: report.pdf]", text)
        self.assertIn("ACME annual report", text)
        self.assertIn("He co-founded the company.", text)

    def test_router_rewrites_until_the_passages_are_relevant(self):
        self.assertEqual(route_retrieval(0.2, 0, 0, 2), "rewrite")
        self.assertEqual(route_retrieval(0.8, 2, 0, 2), "generate")
        self.assertEqual(route_retrieval(0.2, 1, 2, 2), "generate")
        self.assertEqual(route_retrieval(0.1, 0, 2, 2), "fallback")
        self.assertEqual(parse_relevance("0.7"), 0.7)
        self.assertEqual(parse_relevance("not a score"), 0.5)

    def test_nul_bytes_are_removed(self):
        self.assertEqual(_strip_nul("manual\x00section"), "manualsection")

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
        self.assertEqual(weights, [0.3, 0.7])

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


class AgenticLoopTests(unittest.TestCase):
    def _agent(self, search):
        from unittest.mock import patch

        from langchain_core.messages import AIMessage

        from app.agent import ProductionAgent

        def invoke(messages):
            content = messages[-1].content
            if "Relevance score" in content:
                return AIMessage(content=search.scores.pop(0))
            if "Rewritten query" in content:
                search.rewrites += 1
                return AIMessage(content="install langgraph pip")
            return AIMessage(content="Install it with pip.")

        with patch("app.agent.Corpus") as corpus_cls, patch("app.agent.ChatOpenAI") as llm_cls:
            corpus = corpus_cls.return_value
            corpus.ready = True
            corpus.error = ""
            corpus.search.side_effect = search
            llm_cls.return_value.invoke.side_effect = invoke
            return ProductionAgent()

    def test_relevant_passages_go_straight_to_the_answer(self):
        doc = Document(page_content="Install LangGraph with pip.", metadata={"source": "guide.md"})

        def search(*_args, **_kwargs):
            search.calls += 1
            return [doc], False, [0.3, 0.7]

        search.calls = 0
        search.scores = ["0.9"]
        search.rewrites = 0
        result = self._agent(search).invoke("How do I install LangGraph?")
        self.assertEqual(result["response"], "Install it with pip.")
        self.assertEqual(search.calls, 1)
        self.assertEqual(search.rewrites, 0)
        self.assertEqual(result["sources"], ["guide.md"])

    def test_weak_passages_are_rewritten_and_retrieved_again(self):
        weak = Document(page_content="The weather is mild.", metadata={"source": "weather.md"})
        useful = Document(page_content="Install LangGraph with pip.", metadata={"source": "guide.md"})
        found = [[weak], [useful]]

        def search(*_args, **_kwargs):
            search.calls += 1
            return found.pop(0), False, [0.3, 0.7]

        search.calls = 0
        search.scores = ["0.1", "0.9"]
        search.rewrites = 0
        result = self._agent(search).invoke("How do I install LangGraph?")
        self.assertEqual(result["response"], "Install it with pip.")
        self.assertEqual(search.calls, 2)
        self.assertEqual(search.rewrites, 1)
        self.assertEqual(result["sources"], ["guide.md"])

    def test_no_relevant_passage_abstains_after_retries(self):
        def search(*_args, **_kwargs):
            search.calls += 1
            return [], False, [0.3, 0.7]

        search.calls = 0
        search.scores = []
        search.rewrites = 0
        result = self._agent(search).invoke("How do I make pizza?")
        self.assertIn("I don't have this information", result["response"])
        self.assertTrue(result["abstained"])
        self.assertEqual(search.calls, 3)
        self.assertEqual(search.rewrites, 2)


if __name__ == "__main__":
    unittest.main()
