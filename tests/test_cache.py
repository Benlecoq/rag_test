import unittest

from app.cache import ResponseCache


class CacheTests(unittest.TestCase):
    def test_get_returns_the_response_string(self):
        cache = ResponseCache(ttl_seconds=30)
        cache.set("What is Python?", "A language.")
        self.assertEqual(cache.get("  what is python? "), "A language.")
        self.assertIsNone(cache.get("something else"))

    def test_ttl_expires_the_entry(self):
        cache = ResponseCache(ttl_seconds=10)
        cache.set("q", "a")
        cache._cache[cache._make_key("q")]["timestamp"] -= 11
        self.assertIsNone(cache.get("q"))

    def test_semantic_hit_and_miss(self):
        cache = ResponseCache(ttl_seconds=30)
        cache.set(
            "hello",
            "world",
            metadata={"sources": ["guide"]},
            embedding=[1.0, 0.0, 0.0],
        )
        hit = cache.get_similar([0.99, 0.01, 0.0])
        self.assertIsNotNone(hit)
        self.assertEqual(hit["response"], "world")
        self.assertIsNone(cache.get_similar([0.0, 1.0, 0.0]))

    def test_later_set_keeps_the_embedding(self):
        cache = ResponseCache(ttl_seconds=30)
        cache.set("hello", "world", embedding=[1.0, 0.0])
        cache.set("hello", "world revised")
        self.assertEqual(cache.get_similar([1.0, 0.0])["response"], "world revised")


if __name__ == "__main__":
    unittest.main()
