"""Routing, persistence and prompt boundaries for built-in methods."""
from unittest import TestCase
from unittest.mock import Mock
from typing import get_args

from pydantic import BaseModel
import test_research_modes as modes
from deep_research import skills
from deep_research.adapters.providers import ModelReply
from deep_research.services.conversations import handle_follow_up


class Empty(BaseModel):
    pass


class SkillTests(TestCase):
    setUp = modes.ModeApiTests.setUp
    create = modes.ModeApiTests.create
    context = modes.ModeApiTests.context

    def route(self, requested, suggested, chat=False):
        key = self.create("auto", research_skill=requested, budget_overrides={"max_search_calls": 3})
        ctx = self.context(key)
        ctx.provider = Mock()
        ctx.provider.ask.return_value = ModelReply({
            "research_mode": "quick", "skill": suggested,
            "action": "answer" if chat else "research", "answer_kind": "chat" if chat else "evidence",
            "answer": "你好" if chat else "",
        }, (20, 10))
        self.assertEqual(handle_follow_up(ctx), chat)
        self.assertEqual(handle_follow_up(ctx), chat)
        self.assertEqual(ctx.provider.ask.call_count, 1)
        self.assertEqual(ctx.read().run.budget.max_search_calls, 3)
        return ctx

    def test_resources(self):
        self.assertEqual(set(get_args(skills.Skill)), set(skills.CATALOG) | {"general"})
        for key in skills.CATALOG:
            self.assertEqual(set(skills._load(key)), set(skills.STAGES.values()))
            for purpose in skills.STAGES:
                self.assertIn(skills.label(key), skills.guidance(key, purpose))
            for purpose in ("compress", "follow_up", "grounding"):
                self.assertEqual(skills.guidance(key, purpose), "")

    def test_auto(self):
        ctx = self.route("auto", "technology-comparison")
        data = self.client.get(f"/api/runs/{ctx.run_id}").json()
        self.assertEqual(data["skill_selected"], "technology-comparison")
        ctx.provider.ask.return_value = ModelReply({}, (20, 10))
        for purpose, term in [("plan", "业务约束"), ("query", "硬件"), ("verify", "迁移代价"), ("compose", "分场景建议")]:
            ctx.ask(purpose, "test", {}, Empty)
            prompt = ctx.provider.ask.call_args.args[1]
            self.assertIn(term, prompt)
            self.assertNotIn("文献综述", prompt)

    def test_manual(self):
        self.assertEqual(self.route("paper-analysis", "industry-research").read().skill_selected, "paper-analysis")

    def test_general(self):
        self.assertEqual(self.route("general", "industry-research").read().skill_selected, "general")

    def test_invalid_suggestion(self):
        self.assertEqual(self.route("auto", "../unknown").read().skill_selected, "general")

    def test_chat_and_follow_up(self):
        ctx = self.route("paper-analysis", "paper-analysis", True)
        self.assertIsNone(ctx.read().skill_selected)
        result = self.client.post(f"/api/conversations/{ctx.run_id}/messages",
                                  json={"question": "核查这个说法", "research_skill": "fact-checking"})
        self.assertEqual(result.status_code, 202, result.text)
        self.assertEqual(self.client.get("/api/runs/" + result.json()["id"]).json()["research_skill"], "fact-checking")

    def test_invalid_request(self):
        result = self.client.post("/api/runs", json={"question": "test", "research_skill": "../custom"})
        self.assertEqual(result.status_code, 422)
