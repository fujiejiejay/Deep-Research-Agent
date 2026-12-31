"""为节点提供共享依赖、调用预算和统一的重试策略。"""

import json
import time
from contextlib import contextmanager, nullcontext
from threading import local, Lock
from dataclasses import dataclass, field
from decimal import Decimal
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from pydantic import BaseModel, ValidationError

from ..adapters.providers import ProviderError
from ..domain.task import TaskUsage
from ..persistence.memory import MemoryRepository
from ..persistence.records import ModelCall, RunRecord
from ..persistence.runs import LeaseLost, RunNotFound, RunRepository, now, replace
from ..settings import Settings
from .control import attempt_elapsed, elapsed
from .retrieval import SharedRetrieval


class StopResearch(Exception):
    """Stop submitting new work when the user cancels or a quota is spent."""


class AttemptSuperseded(StopResearch):
    """A task attempt has timed out or been replaced; its state writes are fenced."""


@dataclass
class Execution:
    settings: Settings
    runs: RunRepository
    memory: MemoryRepository
    provider: object
    research_graph: object
    owner_id: UUID
    run_id: UUID
    lease: str
    _model_failure: ProviderError | None = field(default=None, init=False, repr=False)
    retrieval: SharedRetrieval = field(default_factory=SharedRetrieval, init=False, repr=False)
    _attempt_scope: object = field(default_factory=local, init=False, repr=False)
    _failed_verifications: set[str] = field(default_factory=set, init=False, repr=False)
    defer_rate_limits: bool = False
    _mode_lock: object = field(default_factory=Lock, init=False, repr=False)

    def check_model_wait(self, attempt_id=None, purpose=None):
        if self._model_failure is not None:raise self._model_failure
        record=self.read()
        if record.cancel_requested:raise StopResearch('调研已取消')
        if record.run.budget.max_elapsed_seconds is not None and elapsed(record)>=record.run.budget.max_elapsed_seconds:
            raise StopResearch('调研时间预算已用完')
        if purpose:
            from .budget_policy import time_left
            left = time_left(record, purpose)
            if left is not None and left <= 0:
                raise StopResearch("已到当前阶段时间上限")
        if attempt_id is not None:
            attempt=record.attempts[attempt_id]
            if attempt.status.value!='running':raise AttemptSuperseded('子任务尝试已结束')
            if record.task_dispositions.get(attempt.task_id) in {'stopped','removed','expanded'}:raise StopResearch('子任务已停止')
            if attempt.started_at and attempt_elapsed(attempt)>=record.tasks[attempt.task_id].budget.max_elapsed_seconds:raise StopResearch('子任务时间预算已用完')

    def pause_model(self, error: ProviderError):
        self._model_failure=error
        def pause(record):
            record.issue=str(error)
            record.provider_pause={'service':'model','status_code':error.status_code,'provider_code':error.provider_code,
                'message':'模型服务持续限流，已停止本轮新增模型请求；保留来源和候选发现，稍后续跑',
                'retry_after':error.retry_after,'at':now().isoformat()}
        self.change(pause,'provider_paused',message='模型服务持续限流，已暂停新增请求并保留进度')

    def read(self) -> RunRecord:
        try:
            return self.runs.get(self.run_id, self.owner_id)
        except RunNotFound as error:
            raise LeaseLost from error

    @contextmanager
    def bind_attempt(self, attempt_id: UUID):
        previous = getattr(self._attempt_scope, 'attempt_id', None)
        self._attempt_scope.attempt_id = attempt_id
        try: yield
        finally: self._attempt_scope.attempt_id = previous

    def change(self, apply, kind: str | None = None, *, allow_terminal_attempt: bool = False, commit_effect=None, **payload) -> RunRecord:
        event = (kind, payload) if kind else None
        bound = getattr(self._attempt_scope, 'attempt_id', None)
        def guarded(record):
            if bound is not None and not allow_terminal_attempt:
                attempt = record.attempts.get(bound)
                if attempt is None or attempt.status.value != 'running':
                    raise AttemptSuperseded('旧的子任务尝试已结束或被接管，拒绝继续写入')
            apply(record)
        return self.runs.change(self.run_id, self.owner_id, guarded, lease=self.lease, event=event, commit_effect=commit_effect)

    def notice(self, kind: str, message: str, **payload) -> None:
        self.change(lambda record: None, kind, message=message, **payload)

    def admit(self, attempt_id: UUID | None, tokens: int = 0, searches: int = 0,
              call: ModelCall | None = None) -> None:
        def reserve(record: RunRecord):
            budget = record.run.budget
            if record.cancel_requested:
                raise StopResearch("调研已取消")
            if self._model_failure is not None and (tokens or searches):
                raise StopResearch(str(self._model_failure))
            if budget.max_elapsed_seconds is not None and elapsed(record) >= budget.max_elapsed_seconds:
                raise StopResearch("调研时间预算已用完")
            if budget.max_model_tokens is not None and record.charged_tokens + tokens > budget.max_model_tokens:
                raise StopResearch("调研 Token 预算已用完")
            if record.charged_searches + searches > budget.max_search_calls:
                raise StopResearch("调研检索预算已用完")
            if self.settings.run_token_limit and record.charged_tokens + tokens > self.settings.run_token_limit:
                raise StopResearch("服务器单次调研 Token 上限已用完")
            if call is not None:
                price = self.settings.prices.get(call.model)
                if price:
                    call.prices = (price.input, price.output)
                elif self.settings.input_price_per_million is not None and self.settings.output_price_per_million is not None:
                    call.prices = (self.settings.input_price_per_million, self.settings.output_price_per_million)
            cost = self._cost(tokens, 0, upper=True, prices=call.prices if call else None)
            ceiling = budget.max_model_cost_usd
            if self.settings.research_max_cost_usd is not None:
                admin_ceiling = Decimal(str(self.settings.research_max_cost_usd))
                ceiling = min(ceiling, admin_ceiling) if ceiling is not None else admin_ceiling
            if ceiling is not None:
                if cost is None and tokens:
                    raise StopResearch("设置费用上限时需要配置模型单价")
                current = record.charged_model_usd
                if current + (cost or 0) > ceiling:
                    raise StopResearch("调研费用预算已用完")
            from .budget_policy import closing
            if (call or attempt_id) and closing(record, call.purpose if call else "collect", tokens, cost or 0):
                raise StopResearch("已为核验与报告保留预算，停止新增研究")
            # 总预算与单个尝试的额度在同一事务中扣减。
            if attempt_id is not None:
                self._reserve_attempt(record, attempt_id, tokens, searches)
            record.charged_tokens += tokens
            record.active_reserved_tokens += tokens
            record.charged_searches += searches
            record.charged_model_usd += cost or 0
            if tokens:
                record.cost_configured = cost is not None
            if call is not None:
                if len(record.model_calls)>=budget.max_model_calls:
                    raise StopResearch('调研模型请求次数预算已用完，请调整请求额度后再续跑')
                record.scheduler.model_wait_seconds+=call.wait_seconds
                record.model_calls.append(call)

        def debit(tx, record):
            month = call.started_at.strftime("%Y-%m")
            owner = str(self.owner_id)
            tx.run("INSERT INTO research_monthly_usage(owner_id,period) VALUES(?,?) "
                   "ON CONFLICT(owner_id,period) DO NOTHING", (owner, month))
            row = tx.run("SELECT tokens FROM research_monthly_usage WHERE owner_id=? AND period=?" + tx.row_lock,
                         (owner, month)).fetchone()
            maximum = self.settings.monthly_token_limits.get(self.owner_id)
            if maximum is not None and row["tokens"] + tokens > maximum:
                raise StopResearch("工作区本月剩余 Token 不足以预留本次调用")
            tx.run("UPDATE research_monthly_usage SET tokens=tokens+? WHERE owner_id=? AND period=?",
                   (tokens, owner, month))
        self.change(reserve, commit_effect=debit if call is not None else None)

    def check_wait(self, attempt_id: UUID) -> None:
        """只读检查取消、时限、预算和尝试有效性；等待共享检索时轮询使用，不写运行记录。"""
        record = self.read()
        budget = record.run.budget
        if record.cancel_requested:
            raise StopResearch("调研已取消")
        if budget.max_elapsed_seconds is not None and elapsed(record) >= budget.max_elapsed_seconds:
            raise StopResearch("调研时间预算已用完")
        if budget.max_model_tokens is not None and record.charged_tokens > budget.max_model_tokens:
            raise StopResearch("调研 Token 预算已用完")
        if record.charged_searches > budget.max_search_calls:
            raise StopResearch("调研检索预算已用完")
        ceiling = budget.max_model_cost_usd
        if ceiling is not None and record.charged_model_usd > ceiling:
            raise StopResearch("调研费用预算已用完")
        attempt = record.attempts[attempt_id]
        if attempt.status.value != 'running':
            raise AttemptSuperseded('该子任务尝试已结束，不能继续提交请求')
        if record.task_dispositions.get(attempt.task_id) in {'stopped', 'removed', 'expanded'}:
            raise StopResearch('子任务已停止或由新任务接替')
        task_budget = record.tasks[attempt.task_id].budget
        if attempt.started_at and attempt_elapsed(attempt) >= task_budget.max_elapsed_seconds:
            raise StopResearch("子任务时间预算已用完")
        reserved = record.attempt_token_reservations.get(attempt_id, 0)
        if ((task_budget.max_model_tokens is not None and reserved > task_budget.max_model_tokens)
                or attempt.usage.search_calls > task_budget.max_search_calls):
            raise StopResearch("子任务工具预算已用完")

    def _reserve_attempt(self, record: RunRecord, attempt_id: UUID, tokens: int, searches: int):
        attempt = record.attempts[attempt_id]
        if attempt.status.value != 'running':
            raise AttemptSuperseded('该子任务尝试已结束，不能继续提交请求')
        if record.task_dispositions.get(attempt.task_id) in {'stopped', 'removed', 'expanded'}:
            raise StopResearch('子任务已停止或由新任务接替')
        budget = record.tasks[attempt.task_id].budget
        if attempt.started_at and attempt_elapsed(attempt) >= budget.max_elapsed_seconds:
            raise StopResearch("子任务时间预算已用完")
        reserved = record.attempt_token_reservations.get(attempt_id, 0) + tokens
        if ((budget.max_model_tokens is not None and reserved > budget.max_model_tokens)
                or attempt.usage.search_calls + searches > budget.max_search_calls):
            raise StopResearch("子任务工具预算已用完")
        record.attempt_token_reservations[attempt_id] = reserved
        record.attempts[attempt_id] = replace(
            attempt, usage=replace(attempt.usage, search_calls=attempt.usage.search_calls + searches)
        )

    def _cost(self, inputs: int, outputs: int, *, upper: bool = False, prices=None) -> Decimal | None:
        input_price = self.settings.input_price_per_million
        output_price = self.settings.output_price_per_million
        if prices is not None:
            input_price, output_price = prices
        if input_price is None or output_price is None:
            return None
        if upper:
            return inputs * Decimal(str(max(input_price, output_price))) / 1_000_000
        return (inputs * Decimal(str(input_price)) + outputs * Decimal(str(output_price))) / 1_000_000

    def settle(self, attempt_id: UUID | None, reserved: int, usage: tuple[int, int] | None,
               *, call_id: UUID | None = None, status: str = 'succeeded', error: str | None = None,
               http_seconds: float = 0, validation_seconds: float = 0) -> None:
        adjustment = None
        def book(record: RunRecord):
            nonlocal adjustment
            if call_id is not None:
                call = next(c for c in record.model_calls if c.id == call_id)
                if call.status != 'in_flight':
                    return  # A receipt must never be applied twice.
                call.status = 'unknown' if usage is None else status
                call.input_tokens = usage[0] if usage else None
                call.output_tokens = usage[1] if usage else None
                call.duration_seconds = max(0, (now() - call.started_at).total_seconds())
                call.error = error
                call.http_seconds=http_seconds;call.validation_seconds=validation_seconds
            record.active_reserved_tokens = max(0, record.active_reserved_tokens - reserved)
            if usage is None:
                # Budget stays conservative; display confirmed and unknown separately.
                record.unknown_tokens += reserved
                record.token_usage_complete = False
                return
            inputs, outputs = usage
            record.confirmed_input_tokens += inputs
            record.confirmed_output_tokens += outputs
            difference = inputs + outputs - reserved
            if call_id is not None:
                adjustment = (difference, str(self.owner_id), call.started_at.strftime("%Y-%m"))
            prices = call.prices if call_id is not None else None
            actual_cost = self._cost(inputs, outputs, prices=prices)
            estimated = self._cost(reserved, 0, upper=True, prices=prices)
            record.charged_tokens += difference
            record.charged_model_usd += (actual_cost or 0) - (estimated or 0)
            if attempt_id is not None:
                attempt = record.attempts[attempt_id]
                record.attempt_token_reservations[attempt_id] += difference
                counted = TaskUsage(
                    search_calls=attempt.usage.search_calls,
                    pages_read=attempt.usage.pages_read,
                    input_tokens=(attempt.usage.input_tokens or 0) + inputs,
                    output_tokens=(attempt.usage.output_tokens or 0) + outputs,
                    model_cost_usd=(attempt.usage.model_cost_usd or 0) + actual_cost if actual_cost is not None else None,
                )
                record.attempts[attempt_id] = replace(attempt, usage=counted)

        def reconcile(tx, record):
            if adjustment:
                tx.run("UPDATE research_monthly_usage SET tokens=tokens+? WHERE owner_id=? AND period=?", adjustment)
        self.change(book, allow_terminal_attempt=True, commit_effect=reconcile if call_id else None)

    def ask(self, purpose: str, instruction: str, data: dict, response_type: type[BaseModel],
            attempt_id: UUID | None = None):
        from .research_modes import resolve, call_level
        record = self.read()
        if purpose in {"mode_select","compress"} or (purpose == "follow_up" and record.research_mode == "auto" and not record.mode_selected):
            level = "quick"
        else:
            level = call_level(resolve(self), purpose)
        from ..skills import guidance
        instruction += guidance(record.skill_selected, purpose)
        route = getattr(type(self.provider), "for_purpose", None)
        tier = getattr(type(self.provider), "for_research", None)
        if tier and record.research_mode:
            provider = tier(self.provider, purpose, record.mode_selected or record.depth)
        else:
            provider = route(self.provider, purpose) if route else self.provider
        from .gateway import invoke
        from .telemetry import span

        def call(target):
            slot = getattr(type(target), "model_slot", None)
            waiting = time.monotonic()
            with span("llm." + purpose, run_id=str(self.run_id), attempt_id=str(attempt_id or "")):
                with slot(target, lambda: self.check_model_wait(attempt_id, purpose)) if slot else nullcontext():
                    return self._ask(purpose, instruction, data, response_type, attempt_id, waiting, target, level)

        try:
            return invoke(provider, call)
        except ProviderError as error:
            if self.defer_rate_limits and error.status_code==429 and self._model_failure is None:
                self.pause_model(error)
            raise

    def _ask(self, purpose: str, instruction: str, data: dict, response_type: type[BaseModel],
             attempt_id: UUID | None = None, waiting: float | None = None, provider=None, research_level=None):
        provider = provider or self.provider
        from .research_modes import ANALYSIS, PLANNING
        if research_level and purpose in {"plan", "replan"}:
            instruction += "\n" + PLANNING[research_level]
        elif research_level and purpose in {"verify", "synthesize", "grounding", "compose", "final_review", "follow_up"}:
            instruction += "\n" + ANALYSIS[research_level]
        schema = response_type.model_json_schema()
        data = {**data, '_current_time_utc': now().isoformat()}
        correction = ''
        expanded = False
        provider_failures=schema_failures=rate_failures=0
        logical_id=uuid4();retry_kind='initial';waiting=waiting or time.monotonic()
        # One provider retry and one schema correction have independent, bounded allowances.
        for index in range(3):
            if self._model_failure is not None:
                raise ProviderError(str(self._model_failure), usage=(0, 0), status_code=self._model_failure.status_code)
            current=self.read()
            if len(current.model_calls)>=current.run.budget.max_model_calls:
                raise StopResearch('调研模型请求次数预算已用完')
            prepare=getattr(type(provider),'prepare_model_call',None)
            if prepare:prepare(provider)
            self.check_model_wait(attempt_id)
            current_instruction = instruction + correction
            prompt = json.dumps([current_instruction, data, schema], ensure_ascii=False).encode()
            from .budget_policy import output_cap, time_left
            max_output = output_cap(current, purpose, self.settings.model_max_output_tokens, data, expanded)
            if purpose == "mode_select":
                max_output = min(max_output, 1024)
            if purpose == "compress":
                max_output = min(max_output, 2048)
            from .context_window import output_limit
            max_output = output_limit(self.settings, prompt, max_output, conversation=purpose in {"compress","follow_up"})
            # Explicit finite budgets still bound requests; None bypasses token caps.
            record = self.read()
            prompt_reservation = len(prompt) + 128
            if self.settings.run_token_limit:
                max_output = min(max_output, self.settings.run_token_limit - record.charged_tokens - prompt_reservation)
            if record.run.budget.max_model_tokens is not None:
                max_output = min(max_output, record.run.budget.max_model_tokens
                                 - record.charged_tokens - prompt_reservation)
            if attempt_id is not None:
                task_budget = record.tasks[record.attempts[attempt_id].task_id].budget
                if task_budget.max_model_tokens is not None:
                    max_output = min(max_output, task_budget.max_model_tokens
                                     - record.attempt_token_reservations.get(attempt_id, 0) - prompt_reservation)
            if max_output <= 0:
                raise StopResearch("调研或子任务 Token 预算不足以提交模型请求")
            reserved = prompt_reservation + max_output
            configured_model = getattr(getattr(provider, 'settings', None), 'model', None)
            model_name = configured_model if isinstance(configured_model, str) and configured_model else (self.settings.model or 'unknown')
            call = ModelCall(id=uuid4(), purpose=purpose, model=model_name,
                             attempt_id=attempt_id, try_number=index + 1, started_at=now(), reserved_tokens=reserved,
                             logical_request_id=logical_id,retry_kind=retry_kind,wait_seconds=max(0,time.monotonic()-waiting))
            if research_level:
                from .research_modes import parameters
                config = getattr(provider, "settings", None)
                body, control = parameters(config or self.settings, research_level, purpose, recovery=expanded)
                call.research_mode = research_level
                call.thinking_control = control
                call.reasoning_effort = body.get("reasoning_effort")
            self.admit(attempt_id, tokens=reserved, call=call)
            sent=time.monotonic()
            try:
                scope = getattr(type(provider), "thinking_scope", None)
                timeout = getattr(type(provider), "timeout_scope", None)
                left = time_left(self.read(), purpose)
                if left is not None and left <= 0:
                    raise StopResearch("已到当前阶段的时间上限")
                deadline = timeout(provider, left) if timeout and left is not None else nullcontext()
                recovery = getattr(type(provider), "length_recovery", None)
                recover = recovery(provider, expanded) if recovery else nullcontext()
                with deadline, recover, scope(provider, research_level) if scope else nullcontext():
                    reply = provider.ask(purpose, current_instruction, data, schema, max_output)
            except StopResearch as error:
                # Provider gates check cancellation before sending; release an unsent reservation.
                self.settle(attempt_id,reserved,(0,0),call_id=call.id,status='failed',error=str(error))
                raise
            except ProviderError as error:
                provider_failures+=1
                if error.status_code==429:rate_failures+=1
                self.settle(attempt_id, reserved, error.usage, call_id=call.id, status='failed', error=str(error),http_seconds=time.monotonic()-sent)
                if error.status_code in {401, 402, 403}:
                    self._model_failure = error
                    self.change(lambda r, message=str(error): setattr(r, 'issue', message), 'provider_error', message=str(error))
                if error.status_code==429 and (self.defer_rate_limits or rate_failures>=2 or (error.retry_after or 0)>30):
                    self.pause_model(error)
                    raise
                if (error.provider_code == "output_length" and not expanded and index < 2 and
                        (output_cap(current, purpose, self.settings.model_max_output_tokens, data, True) > max_output
                         or (research_level and call.reasoning_effort and call.thinking_control == "native"))):
                    expanded = True
                    correction = "上次输出截断。保留必需字段，直接输出紧凑完整的JSON，避免重复和长篇解释。"
                    if purpose == "extract":
                        correction += "最多提取3条不同来源的关键事实，每条引文尽量少于100字。"
                    retry_kind = "provider"
                    waiting = time.monotonic()
                    continue
                if not error.retryable or provider_failures>=2 or index == 2:
                    raise
                retry_kind='provider';waiting=time.monotonic()
                if error.status_code!=429 or prepare is None:
                    self._backoff(provider_failures-1, error.retry_after)
                continue
            http_seconds=time.monotonic()-sent
            validating=time.monotonic()
            try:
                answer = response_type.model_validate(reply.payload)
            except ValidationError as error:
                schema_failures+=1
                issues = [{'field': '.'.join(map(str, row['loc'])), 'type': row['type']}
                          for row in error.errors(include_input=False)[:8]]
                detail='模型输出与约定的数据结构不一致：'+json.dumps(issues,ensure_ascii=False)
                self.settle(attempt_id, reserved, reply.usage, call_id=call.id,
                            status='invalid', error=detail,http_seconds=http_seconds,validation_seconds=time.monotonic()-validating)
                if schema_failures>=2 or index == 2:
                    raise ProviderError("模型输出与约定的数据结构不一致") from error
                correction = '\n上一次输出未通过结构校验，请纠正这些字段并重新返回完整 JSON：' + json.dumps(issues, ensure_ascii=False)
                retry_kind='schema';waiting=time.monotonic()
                continue
            self.settle(attempt_id, reserved, reply.usage, call_id=call.id,http_seconds=http_seconds,validation_seconds=time.monotonic()-validating)
            return answer

    def recover_unfinished_calls(self) -> None:
        if not any(c.status == 'in_flight' for c in self.read().model_calls):
            return
        def recover(record):
            for call in record.model_calls:
                if call.status == 'in_flight':
                    call.status = 'unknown'
                    call.error = '执行中断，未收到供应商用量回执'
                    record.active_reserved_tokens = max(0, record.active_reserved_tokens - call.reserved_tokens)
                    record.unknown_tokens += call.reserved_tokens
                    record.token_usage_complete = False
        self.change(recover)

    def _backoff(self, index: int, retry_after: float | None = None) -> None:
        if retry_after is not None and retry_after > 30:
            raise StopResearch('服务要求较长时间后重试，已保留进度，请稍后续跑')
        delay = min(30, max(0.5 * 2 ** index, retry_after or 0))
        # Check before and after waiting; no new request can ignore cancellation.
        if self.read().cancel_requested:
            raise StopResearch('调研已取消')
        time.sleep(delay)
        if self.read().cancel_requested:
            raise StopResearch('调研已取消')

    def search(self, attempt_id: UUID, query: str):
        record = self.read()
        mode = record.source_mode
        knowledge_hits = []
        if mode in {'kb', 'library', 'hybrid'}:
            from .knowledge import KnowledgeError, knowledge_for
            try:
                knowledge_hits = knowledge_for(self.settings, self.runs.database).search(record.run.owner_id, query)
            except KnowledgeError as error:
                raise ProviderError(str(error)) from error
        web_hits = self.retrieval.search(self, attempt_id, query) if mode in {'web', 'hybrid'} else []
        merged, seen = [], set()
        for hit in [*knowledge_hits, *web_hits]:
            if hit.url in seen:
                continue
            seen.add(hit.url)
            merged.append(hit)
        return merged

    def extract(self, attempt_id: UUID, hits):
        knowledge = [hit for hit in hits if (urlsplit(hit.url).hostname or '') == 'kb.local']
        web = [hit for hit in hits if (urlsplit(hit.url).hostname or '') != 'kb.local']
        pages = self.retrieval.extract(self, attempt_id, web) if web else []
        return [*knowledge, *pages]

    def embedding(self, text: str) -> list[float] | None:
        if self.settings.local_embeddings_enabled:
            from .embeddings import local_embedding
            # Local CPU inference has no provider Token charge.
            return local_embedding(self.settings, text)
        if not self.settings.embeddings_model:
            return None
        amount = len(text[:2400].encode()) + 64
        # Embedding providers can omit usage. Keep an upper-bound reservation.
        self.admit(None, tokens=amount)
        try:
            vector = self.provider.embed(text)
        except ProviderError as error:
            self.settle(None, amount, error.usage)
            raise
        else:
            self.settle(None, amount, None)
            return vector

    def _search_call(self, attempt_id, call, argument):
        for index in range(2):
            self.admit(attempt_id, searches=1)
            try:
                return call(argument)
            except ProviderError as error:
                if not error.retryable or index == 1:
                    raise
                self._backoff(index, error.retry_after)
