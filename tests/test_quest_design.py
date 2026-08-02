import importlib.util
import json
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


def all_blocks_design():
    return {
        "opening": "我们一起来解决这个问题！",
        "steps": [
            {"type": "narrate", "step_id": "start", "text": "事情是这样的。"},
            {
                "type": "inquiry", "step_id": "ask", "prompt": "你想先问什么？",
                "context": "问题要具体并且与任务相关", "max_turns": 2,
            },
            {
                "type": "choice", "step_id": "choose", "scenario": "你决定怎么做？",
                "options": [
                    {"text": "先调查", "leads_to": None},
                    {"text": "直接行动", "leads_to": "debate"},
                ],
            },
            {
                "type": "sort", "step_id": "sort", "prompt": "把线索分类",
                "items": [
                    {"text": "线索A", "correct_bucket": "use"},
                    {"text": "线索B", "correct_bucket": "skip"},
                    {"text": "线索C", "correct_bucket": "use"},
                ],
                "buckets": [{"id": "use", "label": "要用"}, {"id": "skip", "label": "暂不用"}],
            },
            {
                "type": "cards", "step_id": "cards", "prompt": "选数据",
                "cards": [
                    {"text": "卡1", "is_key": True}, {"text": "卡2", "is_key": True},
                    {"text": "卡3", "is_key": True}, {"text": "卡4", "is_key": False},
                    {"text": "卡5", "is_key": False}, {"text": "卡6", "is_key": False},
                ],
            },
            {
                "type": "debate", "step_id": "debate", "stance": "AI可以自己决定",
                "prompt": "来反驳我", "max_turns": 2, "concede_on": "说出真实后果",
            },
            {
                "type": "create", "step_id": "create", "prompt": "写你的方案",
                "ai_example": "橙橙的通用方案", "context": "有孩子自己的经验",
            },
            {"type": "narrate", "step_id": "end", "text": "我们做到了。"},
        ],
    }


class CaptureHandler:
    def __init__(self):
        self.status = None
        self.payload = None

    def _send(self, status, body, *args, **kwargs):
        self.status = status
        self.payload = json.loads(body)


class QuestDesignContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = load_server_module()

    def setUp(self):
        self.server.SESSIONS.clear()

    def test_all_seven_blocks_normalize_and_hide_answer_keys(self):
        design = self.server.normalize_quest_steps("demo", all_blocks_design())
        self.assertEqual(
            ["narrate", "inquiry", "choice", "sort", "cards", "debate", "create", "narrate"],
            [step["type"] for step in design["steps"]],
        )

        public = self.server.public_quest_steps(design["steps"])
        self.assertNotIn("context", public[1])
        self.assertNotIn("leads_to", public[2]["options"][0])
        self.assertNotIn("correct_bucket", public[3]["items"][0])
        self.assertNotIn("is_key", public[4]["cards"][0])
        self.assertNotIn("concede_on", public[5])
        self.assertNotIn("context", public[6])
        self.assertTrue(public[2]["options"][0]["option_id"])
        self.assertTrue(public[3]["items"][0]["item_id"])

    def test_choice_branch_must_exist_and_only_jump_forward(self):
        missing = all_blocks_design()
        missing["steps"][2]["options"][0]["leads_to"] = "missing"
        with self.assertRaisesRegex(ValueError, "does not name a step_id"):
            self.server.normalize_quest_steps("demo", missing)

        backward = all_blocks_design()
        backward["steps"][2]["options"][0]["leads_to"] = "start"
        with self.assertRaisesRegex(ValueError, "later step"):
            self.server.normalize_quest_steps("demo", backward)

    def test_inquiry_debate_and_create_interact_without_advancing(self):
        design = self.server.normalize_quest_steps("demo", all_blocks_design())
        session = {
            "theme": self.server.QUEST_THEMES["mao"],
            "history": [], "step_results": {},
        }
        original_llm = self.server.llm
        self.server.llm = lambda *args, **kwargs: json.dumps(
            {"reply": "我听见你的想法了。", "assessment": "specific"},
            ensure_ascii=False,
        )
        try:
            inquiry = self.server._interact_step(session, design["steps"][1], {"text": "哪条线索有时间？"})
            debate = self.server._interact_step(session, design["steps"][5], {"text": "人要承担后果"})
            creation = self.server._interact_step(session, design["steps"][6], {"text": "我的方案有邻居的故事"})
        finally:
            self.server.llm = original_llm

        self.assertEqual(1, inquiry["turn"])
        self.assertTrue(inquiry["can_continue"])
        self.assertEqual("specific", inquiry["assessment"])
        self.assertEqual(1, debate["turn"])
        self.assertTrue(creation["complete"])
        self.assertEqual(6, len(session["history"]))

    def test_step_endpoint_interact_stays_then_next_advances(self):
        design = self.server.normalize_quest_steps("demo", all_blocks_design())
        session = {
            "theme": self.server.QUEST_THEMES["mao"], "steps": design["steps"],
            "step_by_id": {step["step_id"]: step for step in design["steps"]},
            "step_index": 1, "history": [], "journey": self.server.new_journey(),
            "step_results": {},
        }
        self.server.SESSIONS["test"] = session
        original_llm = self.server.llm
        self.server.llm = lambda *args, **kwargs: '{"reply":"回答","assessment":"specific"}'
        try:
            handler = CaptureHandler()
            self.server.H.handle_quest_step(handler, {
                "session": "test", "action": "interact", "step_id": "ask",
                "payload": {"text": "具体问题"},
            })
            self.assertEqual(200, handler.status)
            self.assertEqual(1, session["step_index"])

            self.server.H.handle_quest_step(handler, {
                "session": "test", "action": "next", "step_id": "ask",
                "payload": {"complete": True},
            })
        finally:
            self.server.llm = original_llm

        self.assertEqual(200, handler.status)
        self.assertEqual("choice", handler.payload["step"]["type"])
        self.assertEqual(2, session["step_index"])

    def test_choice_and_sort_results_are_server_validated(self):
        design = self.server.normalize_quest_steps("demo", all_blocks_design())
        steps = design["steps"]
        session = {
            "theme": self.server.QUEST_THEMES["mao"], "steps": steps,
            "step_by_id": {step["step_id"]: step for step in steps},
            "step_index": 2, "history": [], "journey": self.server.new_journey(),
            "step_results": {},
        }
        option = steps[2]["options"][1]
        self.server._record_step_result(session, steps[2], {"choice": option["option_id"]})
        self.assertEqual(5, self.server._resolve_next_step(session, steps[2], {"choice": option["option_id"]}, 2))

        classifications = {item["item_id"]: item["correct_bucket"] for item in steps[3]["items"]}
        self.server._record_step_result(session, steps[3], {"classifications": classifications})
        self.assertEqual(3, session["step_results"]["sort"]["correct"])
        with self.assertRaisesRegex(ValueError, "classify every item"):
            self.server._record_step_result(session, steps[3], {"classifications": {}})

    def test_non_cards_adventure_gets_a_complete_no_failure_report(self):
        design = self.server.normalize_quest_steps("demo", all_blocks_design())
        session = {
            "theme": self.server.QUEST_THEMES["mao"], "steps": design["steps"],
            "step_results": {
                "ask": {"type": "inquiry", "completed": True, "interactions": [{"text": "为什么"}]},
                "choose": {"type": "choice", "completed": True, "text": "先调查"},
                "create": {"type": "create", "completed": True, "creation": "我的作品"},
            },
        }
        report = self.server.build_block_quest_report(session)
        self.assertEqual("完成体验", report["completion_label"])
        self.assertEqual("自主探索", report["badge"]["label"])
        self.assertGreaterEqual(len(report["footprints"]), 4)

    def test_frontend_dispatch_and_protocol_cover_all_blocks(self):
        html = HTML_PATH.read_text(encoding="utf-8")
        handlers = html.split("const handlers = {", 1)[1].split("};", 1)[0]
        for block, renderer in {
            "narrate": "renderNarrateStep", "cards": "renderCardsStep",
            "inquiry": "renderInquiryStep", "choice": "renderChoiceStep",
            "debate": "renderDebateStep", "sort": "renderSortStep",
            "create": "renderCreateStep",
        }.items():
            self.assertIn(f"{block}:{renderer}", handlers)
        self.assertIn("action:'interact'", html)
        self.assertIn("opt.option_id", html)
        self.assertIn("advanceQuest({classifications})", html)
        self.assertIn("function sendInput()", html)


if __name__ == "__main__":
    unittest.main()
