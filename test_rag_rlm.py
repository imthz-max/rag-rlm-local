import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from rag_rlm import Assistant, Index, INSUFFICIENT, Ollama, PLAN


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.docs = self.root / "docs"
        self.docs.mkdir()
        (self.docs / "a.md").write_text("Aster volunteers receive five days of leave.")
        (self.docs / "b.txt").write_text("Comet budgets are due seven days before events.")
        self.index = Index(self.root / "test.sqlite3")
        self.addCleanup(self.index.db.close)
        self.assertEqual(self.index.rebuild(self.docs), 2)

    def test_search_returns_attributed_passage(self):
        row, = self.index.search('Aster leave " OR (')
        self.assertEqual(row[1:3], ("a.md", None))
        self.assertIn("five days", row[3])

    def test_recursive_search_finds_two_separate_sources(self):
        def model(prompt, data):
            if prompt == PLAN:
                return {"questions": ["Aster leave", "Comet budgets"]} if data["question"] == "Policies?" else {}
            ids = [r["id"] for r in data["evidence"]]
            return {"answer": "See " + " ".join(f"[{i}]" for i in ids), "sources": ids}
        bot = Assistant(self.index, model)
        answer, citations = bot.ask("Policies?")
        self.assertNotEqual(answer, INSUFFICIENT)
        self.assertEqual({r[1] for r in citations}, {"a.md", "b.txt"})
        self.assertEqual(len(bot.trace), 3)

    def test_rejects_fabricated_citation(self):
        bot = Assistant(self.index, lambda *_: {"answer": "Incorrect [999]", "sources": [999]})
        self.assertEqual(bot.ask("Aster", recursive=False), (INSUFFICIENT, []))

    def test_no_evidence_does_not_call_model_in_rag_mode(self):
        model = Mock()
        self.assertEqual(Assistant(self.index, model).ask("Platypus", recursive=False), (INSUFFICIENT, []))
        model.assert_not_called()

    def test_limits_recursive_expansion(self):
        counter = 0
        def model(prompt, data):
            nonlocal counter
            counter += 1
            return {"questions": [f"Aster {counter}x", f"Aster {counter}y"]} if prompt == PLAN else {}
        bot = Assistant(self.index, model)
        bot.ask("Aster")
        self.assertEqual(len(bot.trace), 4)
        self.assertLessEqual(counter, 7)

    def test_rebuild_rolls_back_when_no_text_found(self):
        for p in self.docs.iterdir():
            p.write_text("")
        with self.assertRaises(ValueError):
            self.index.rebuild(self.docs)
        self.assertEqual(len(self.index.search("Aster")), 1)

    def test_symlink_outside_docs_not_indexed(self):
        p = self.root / "private.txt"
        p.write_text("DoNotIndexThis")
        (self.docs / "shortcut.txt").symlink_to(p)
        self.index.rebuild(self.docs)
        self.assertEqual(self.index.search("DoNotIndexThis"), [])

    def test_ollama_uses_loopback_without_credentials(self):
        model = Ollama("qwen2.5:3b")
        model.http = Mock()
        model.http.open.return_value = io.BytesIO(json.dumps(
            {"message": {"content": '{"answer": "test"}'}}).encode())
        self.assertEqual(model("system", {}), {"answer": "test"})
        req = model.http.open.call_args.args[0]
        self.assertEqual(req.full_url, "http://127.0.0.1:11434/api/chat")
        self.assertFalse(req.has_header("Authorization"))
        self.assertFalse(json.loads(req.data)["stream"])
        with self.assertRaises(ValueError):
            Ollama("model:cloud")


if __name__ == "__main__":
    unittest.main()
