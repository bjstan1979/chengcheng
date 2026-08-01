import importlib.util
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).parent.parent
SERVER_PATH = ROOT / "chengcheng" / "server.py"
HTML_PATH = ROOT / "chengcheng" / "index.html"


def load_server_module():
    sys.path.insert(0, str(SERVER_PATH.parent))
    spec = importlib.util.spec_from_file_location("chengcheng_quest_server", SERVER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class QuestDesignContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = load_server_module()

    def test_cat_adoption_fallback_is_a_complete_current_ui_design(self):
        design = self.server.normalize_quest_steps(
            "mao", self.server.FALLBACK_QUEST_DESIGNS["mao"]
        )

        self.assertEqual(["narrate", "cards", "narrate", "narrate"], [
            step["type"] for step in design["steps"]
        ])
        cards = design["steps"][1]["cards"]
        self.assertEqual(6, len(cards))
        self.assertEqual(3, sum(card["is_key"] for card in cards))

    def test_design_rejects_blocks_removed_from_the_current_ui(self):
        raw = dict(self.server.FALLBACK_QUEST_DESIGNS["mao"])
        raw["steps"] = [dict(step) for step in raw["steps"]]
        raw["steps"][2] = {
            "type": "choice",
            "scenario": "选一个",
            "options": [{"text": "A"}, {"text": "B"}],
        }

        with self.assertRaisesRegex(ValueError, "not supported by the current UI"):
            self.server.normalize_quest_steps("mao", raw)

    def test_frontend_dispatch_only_references_existing_step_renderers(self):
        html = HTML_PATH.read_text(encoding="utf-8")
        handlers = html.split("const handlers = {", 1)[1].split("};", 1)[0]

        self.assertIn("narrate:renderNarrateStep", handlers)
        self.assertIn("cards:renderCardsStep", handlers)
        for removed in ("renderInquiryStep", "renderChoiceStep", "renderDebateStep",
                        "renderSortStep", "renderCreateStep"):
            self.assertNotIn(removed, handlers)


if __name__ == "__main__":
    unittest.main()
