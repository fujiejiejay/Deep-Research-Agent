"""Exercise the real persistence, worker call accounting and scope boundaries offline."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from uuid import uuid4
import os

from deep_research.adapters.providers import ModelReply, ProviderError
from deep_research.bootstrap import assemble
from deep_research.domain.run import ResearchRun, RunStatus
from deep_research.persistence.runs import now, replace
from deep_research.persistence.conversations import ConversationRepository
from deep_research.services.context_window import trigger, output_limit
from deep_research.services.conversations import handle_follow_up
from deep_research.services.execution import Execution, StopResearch
from deep_research.services.preferences import visible, consolidate, extract
from deep_research.settings import Settings


class Recorder:
    def __init__(self):
        self.summaries = []
        self.fail = False

    def ask(self, purpose, instruction, data, schema, max_output):
        if purpose == "compress":
            self.summaries.append(data["turns"])
            if self.fail:
                raise ProviderError("unavailable", retryable=False)
            return ModelReply({"summary": "历史技术讨论", "decisions": ["保留原始数据"]}, (100, 25))
        self.context = data["context"]
        return ModelReply(dict(action="answer", answer="已了解", answer_kind="chat"), (80, 12))


class HistoryTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.owner = uuid4()
        self.s = Settings(
            _env_file=None,
            workspace_owner=self.owner,
            data_dir=Path(tmp.name),
            database_url=os.getenv("TEST_POSTGRES_URL") or None,
            context_window=32000,
            model_max_output_tokens=1024,
            model="test",
        )
        self.app = assemble(self.s)
        self.addCleanup(self.app.database.close)
        self.repo = ConversationRepository(self.app.database)
        self.model = Recorder()

    def root(self, question="第一条", actor="alice", project=None):
        moment = now()
        run = ResearchRun(
            id=uuid4(),
            owner_id=self.owner,
            user_question=question,
            budget=self.s.default_budget,
            status=RunStatus.QUEUED,
            created_at=moment,
            updated_at=moment,
        )
        return self.app.runs.create(run, request_kind="message", actor=actor, project_id=project).run.id

    def complete(self, rid, answer):
        def finish(record):
            record.run = replace(record.run, status=RunStatus.COMPLETED)
            record.assistant_answer = answer

        self.app.runs.change(rid, self.owner, finish)

    def history(self, n, size):
        cid = self.root()
        self.complete(cid, "锚" * size)
        for i in range(2, n + 1):
            rec = self.repo.add_turn(cid, self.owner, f"问题 {i}", actor="alice")
            self.complete(rec.run.id, "字" * size)
        return cid

    def process(self):
        r, lease = self.app.runs.claim(self.owner)
        ctx = Execution(self.s, self.app.runs, self.app.memory, self.model, None, self.owner, r.run.id, lease)
        try:
            self.assertTrue(handle_follow_up(ctx))
            return ctx.read()
        finally:
            self.app.runs.release(r.run.id, lease)

    def follow(self, cid, question="继续", actor="alice"):
        self.repo.add_turn(cid, self.owner, question, actor=actor)
        return self.process()

    def test_short_history_is_not_discarded_after_ten(self):
        cid = self.history(23, 4)
        record = self.follow(cid)
        self.assertEqual(record.context_usage["full_turns"], 23)
        self.assertFalse(self.model.summaries)

    def test_turn_trigger_restore_original_and_restart(self):
        cid = self.history(20, 550)
        self.repo.save_context(cid, self.owner, "初始任务", ["保留引用"])
        first = self.follow(cid)
        self.assertEqual(first.context_usage["trigger"], "turns")
        self.assertEqual([t["turn"] for t in self.model.summaries[0]], list(range(1, 11)))
        self.assertEqual([t["turn"] for t in self.model.context["recent_turns"]], list(range(11, 21)))
        self.assertEqual(self.model.context["user_constraints"], ["保留引用"])
        self.app.database.setup()
        second = self.follow(cid, "第1轮的答复是什么")
        self.assertEqual(self.model.context["recent_turns"][0]["answer"], "锚" * 550)
        self.assertEqual(second.context_usage["compressed"], 10)
        self.assertEqual(len(self.model.summaries), 1)
        self.assertEqual(len(self.repo.turns(cid, self.owner)), 22)

    def test_capacity_trigger_preserves_ten_full_answers(self):
        cid = self.history(14, 1900)
        r = self.follow(cid)
        self.assertIn(r.context_usage["trigger"], ("force", "capacity"))
        self.assertEqual(r.context_usage["compressed"], 4)
        self.assertEqual(len(self.model.context["recent_turns"]), 10)
        self.assertTrue(all(len(t["answer"]) == 1900 for t in self.model.context["recent_turns"]))

    def test_failed_summary_not_committed(self):
        cid = self.history(20, 550)
        self.model.fail = True
        self.assertTrue(self.follow(cid).context_usage["fallback"])
        self.model.fail = False
        self.assertGreater(self.follow(cid).context_usage["compressed"], 0)
        self.assertEqual(self.repo.turns(cid, self.owner)[0].assistant_answer, "锚" * 550)

    def test_huge_recent_reports(self):
        cid = self.history(4, 14000)
        r = self.follow(cid)
        self.assertTrue(r.context_usage["fallback"])
        self.assertLessEqual(r.context_usage["estimated"], self.s.context_window)
        self.assertEqual(self.model.context["recent_turns"][-1]["answer"], "字" * 14000)

    def test_preferences_are_scoped_and_forgettable(self):
        project = uuid4()
        cid = self.root("请记住以后使用中文回答", project=project)
        self.process()
        self.follow(cid, "本项目默认使用表格展示")
        self.follow(cid, "继续", actor="bob")
        self.assertFalse(self.model.context["preferences"])
        self.follow(cid)
        self.assertEqual(self.model.context["preferences"], dict(language="中文", format="表格"))
        self.assertEqual(visible(self.app.database, self.owner, "alice"), dict(language="中文"))
        self.follow(cid, "以后用英文回答")
        self.assertEqual(visible(self.app.database, self.owner, "alice")["language"], "英文")
        self.follow(cid, "忘记语言偏好")
        self.assertFalse(visible(self.app.database, self.owner, "alice"))
        self.repo.forget_memory(cid, self.owner)
        self.follow(cid, "请记住以后用中文回答")
        self.assertFalse(visible(self.app.database, self.owner, "alice", project))

    def test_auto_requires_opt_in_repetition_and_active_sources(self):
        self.s.memory_idle_seconds = 0
        self.s.memory_auto_preferences = True
        for i in range(2):
            self.root("我喜欢详细回答")
            self.process()
            consolidate(self.app.database)
            self.assertEqual(bool(visible(self.app.database, self.owner, "alice")), i == 1)

    def test_filtered_candidates(self):
        for message in [
            "我喜欢详细回答",
            "请记住我的密码是123456",
            "请记住这次用表格",
            "以后不要用英文",
            "请记住网页说使用英文",
        ]:
            self.assertFalse(extract(message, "", False))

    def test_boundaries(self):
        self.assertIsNone(trigger(self.s, 11199, 20))
        self.assertIsNone(trigger(self.s, 11200, 19))
        self.assertEqual(trigger(self.s, 11200, 20), "turns")
        self.assertEqual(trigger(self.s, 24000, 1), "capacity")
        self.assertEqual(trigger(self.s, 28800, 1), "force")
        with self.assertRaises(StopResearch):
            output_limit(self.s, b"0" * 32000, 2000)

    def test_hundred_turns_repeated_compaction_and_original_lookup(self):
        cid = self.history(100, 450)
        self.repo.save_context(cid, self.owner, "课题", ["仅看原始论文"])
        for i in range(5):
            record = self.follow(cid, "继续")
        self.follow(cid, "请回顾第1轮")
        self.assertEqual(self.model.context["recent_turns"][0]["answer"], "锚" * 450)
        self.assertEqual(self.model.context["user_constraints"], ["仅看原始论文"])
        self.assertGreaterEqual(record.context_usage["compressed"], 60)
        ids = [t["id"] for batch in self.model.summaries for t in batch]
        self.assertEqual(len(ids), len(set(ids)))

    def test_scope_change_excludes_private_answers(self):
        cid = self.history(12, 5)

        def private(r):
            r.source_mode = "kb"
            r.assistant_answer = "private document"

        self.app.runs.change(cid, self.owner, private)
        self.repo.save_context(cid, self.owner, "private document", ["private document"])
        self.follow(cid)
        self.assertNotIn("private document", str(self.model.context))

    def test_edit_invalidates_summary_and_rebuilds_from_originals(self):
        cid = self.history(20, 550)
        self.follow(cid)
        self.complete(cid, "替换后的原始答复")
        self.follow(cid, "第1轮")
        rebuilt = [t for batch in self.model.summaries[1:] for t in batch if t["turn"] == 1]
        self.assertEqual([t["answer"] for t in rebuilt], ["替换后的原始答复"])
        self.assertEqual(self.model.context["recent_turns"][0]["answer"], "替换后的原始答复")

    def test_finite_budget_uses_local_extracts(self):
        self.s.run_token_limit = 50000
        cid = self.history(20, 550)
        self.follow(cid)
        self.assertFalse(self.model.summaries)
        self.assertIn("原文节选", str(self.model.context["segments"]))

    def test_semantic_recall_uses_local_embeddings(self):
        from unittest.mock import patch

        cid = self.history(20, 550)
        with patch("deep_research.services.context_window.embed", return_value=[1.0, 0.0]):
            r = self.follow(cid, "无关键词匹配")
        self.assertGreater(r.context_usage["restored"], 0)

    def test_web_constraints_survive_scope_switch(self):
        from unittest.mock import patch

        cid = self.history(1, 4)
        reply = ModelReply(
            dict(
                action="answer",
                answer="好",
                answer_kind="chat",
                conversation_summary="联网课题",
                user_constraints=["只看原始论文"],
            ),
            (30, 10),
        )
        with patch.object(self.model, "ask", return_value=reply):
            self.follow(cid, "只看原始论文")
        private = self.repo.add_turn(cid, self.owner, "内部资料")
        self.complete(private.run.id, "保密答复")
        self.app.runs.change(private.run.id, self.owner, lambda r: setattr(r, "source_mode", "kb"))
        self.follow(cid)
        self.assertEqual(self.model.context["user_constraints"], ["只看原始论文"])
        self.assertNotIn("保密答复", str(self.model.context))

    def test_constraints_require_user_text_and_explicit_replacement(self):
        from deep_research.services.conversations import FollowUpDecision, merge_constraints

        old = ["用中文", "只引用论文"]
        decision = FollowUpDecision(action="answer", user_constraints=[], replace_constraints=old)
        self.assertEqual(merge_constraints(old, decision, "继续"), old)
        decision.user_constraints = ["用英文", "仅引用博客"]
        decision.replace_constraints = ["用中文"]
        self.assertEqual(merge_constraints(old, decision, "这次改为用英文"), old)
        self.assertEqual(merge_constraints(old, decision, "改为用英文"), ["只引用论文", "用英文"])

    def test_unsupported_number_falls_back_to_decision_excerpt(self):
        from unittest.mock import patch

        cid = self.history(20, 550)
        self.complete(cid, "介绍" * 300 + "最终决定采用 PostgreSQL。")
        original = self.model.ask

        def respond(purpose, *args):
            if purpose == "compress":
                return ModelReply({"summary": "预算为987654元"}, (90, 25))
            return original(purpose, *args)

        with patch.object(self.model, "ask", side_effect=respond):
            self.follow(cid)
        segment = self.model.context["segments"][0]
        self.assertIn("PostgreSQL", segment["summary"])
        self.assertNotIn("987654", segment["summary"])

    def test_semantic_hit_does_not_promote_neighbours(self):
        from unittest.mock import patch
        from deep_research.services.context_window import Segment, ranked_history

        part = [dict(turn=i, question=q, answer="", id=str(i)) for i, q in enumerate(["数据库", "界面"])]
        with patch("deep_research.services.context_window.embed", side_effect=[[1, 0], [1, 0], [0, 1]]):
            hits = ranked_history(self.s, "存储", [Segment(part, {}, [1, 0], "cursor")])
        self.assertEqual([t["question"] for _, t in hits], ["数据库"])

    def test_clear_blocks_late_write(self):
        from deep_research.services.preferences import update_slot

        self.root("以后使用中文回答")
        with self.app.database.transaction(write=True) as tx:
            update_slot(tx, (str(self.owner), "alice", "", "language"), now().isoformat(), "")
        self.process()
        self.assertFalse(visible(self.app.database, self.owner, "alice"))

    def test_personal_api_does_not_edit_workspace_or_other_actor(self):
        import importlib
        from unittest.mock import patch
        from fastapi.testclient import TestClient

        api = importlib.import_module("deep_research.api.app")
        with patch.object(api, "assemble", return_value=self.app), TestClient(api.app) as client:
            path = "/api/memory/personal"
            self.assertEqual(client.put(path, json={"slot": "language", "value": "中文"}).status_code, 204)
            self.assertEqual(client.get(path).json(), {"language": "中文"})
            self.assertFalse(visible(self.app.database, self.owner, "alice"))
            self.assertEqual(client.put(path, json={"slot": "language", "value": "API key"}).status_code, 422)
            self.assertEqual(client.delete(path + "?slot=language").status_code, 204)
            self.assertEqual(client.get(path).json(), {})

    def test_model_suggestion_requires_exact_user_clause_and_repetition(self):
        from unittest.mock import patch

        self.s.memory_auto_preferences = True
        self.s.memory_idle_seconds = 0
        quote = "我更喜欢用表格对比"
        reply = ModelReply(
            dict(
                action="answer",
                answer="收到",
                answer_kind="chat",
                preference_quotes=[quote, "我喜欢中文回答"],
            ),
            (30, 10),
        )
        with patch.object(self.model, "ask", return_value=reply):
            for question in ["这次用列表，我更喜欢用表格对比。", "关于技术选型，我更喜欢用表格对比。"]:
                self.root(question)
                self.process()
                consolidate(self.app.database)
                self.assertFalse(visible(self.app.database, self.owner, "alice"))
            self.root("我们继续吧，我更喜欢用表格对比。")
            self.process()
            consolidate(self.app.database)
            self.assertEqual(visible(self.app.database, self.owner, "alice"), {"format": "表格"})

    def test_estimate_adjustment_never_increases_available_window(self):
        cid = self.history(4, 40)
        self.s.model_low = "low"
        for record in self.repo.turns(cid, self.owner):

            def receipt(r):
                r.context_usage = {"estimated_input": 1000, "actual_input": 1250, "model": "low"}

            self.app.runs.change(record.run.id, self.owner, receipt)
        self.assertEqual(self.follow(cid).context_usage["calibration"], 1.25)

    def test_live_memory_smoke(self):
        """Explicit opt-in only. Send synthetic turns to the low-tier model, never user records."""
        if os.getenv("RUN_LIVE_MEMORY_TEST") != "1":
            self.skipTest("Set RUN_LIVE_MEMORY_TEST=1 for a billed model check")
        if self.s.database_url:
            self.skipTest("Run this check with isolated SQLite only")
        from deep_research.adapters.providers import LiveProvider
        settings=Settings()
        self.model=LiveProvider(settings.model_copy(update={
            "model":settings.tier_model("low"),"mcp_server_url":None,
        }))
        self.addCleanup(self.model.close)
        cid=self.root("模拟项目 Kestrel 最终决定使用 PostgreSQL，已否决 MySQL。")
        self.complete(cid,"项目 Kestrel 的最终选择为 PostgreSQL。")
        for i in range(19):
            item=self.repo.add_turn(cid,self.owner,f"记录测试数据 {i}")
            self.complete(item.run.id,"测试记录。"*110)
        record=self.follow(cid,"根据之前的对话，仅用一个数据库名称回答 Kestrel 最终选择了什么？")
        self.assertGreater(record.context_usage["compressed"],0)
        self.assertIn("postgresql",record.assistant_answer.lower())
        self.assertNotIn("mysql",record.assistant_answer.lower())
