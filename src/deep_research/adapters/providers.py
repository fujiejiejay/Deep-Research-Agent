"""适配 OpenAI 兼容模型与 MCP 搜索、正文提取工具。"""

import json
from contextlib import contextmanager
from contextvars import ContextVar
import logging
import math
import re
from email.utils import parsedate_to_datetime
from datetime import datetime, UTC
from dataclasses import dataclass
from datetime import date

import httpx
from pydantic import TypeAdapter, ValidationError, HttpUrl

from ..persistence.records import SearchHit
from ..settings import Settings
from ..services.sources import publication_date
from ..services.model_gate import ModelGate
from .errors import ProviderError
from .mcp_client import MCPClient
from .mcp_search import MCPSearch


log = logging.getLogger(__name__)
_length_recovery = ContextVar("length_recovery", default=False)
_request_timeout = ContextVar("request_timeout", default=None)




@dataclass
class ModelReply:
    payload: dict
    usage: tuple[int, int] | None


_research_level = ContextVar("research_level", default=None)


class LiveProvider:
    @contextmanager
    def thinking_scope(self, level):
        token = _research_level.set(level)
        try:
            yield
        finally:
            _research_level.reset(token)

    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None):
        if not settings.model or not settings.model_api_key:
            raise ValueError("在线聊天需要模型名称和模型 API Key")
        if settings.model.lower().startswith("glm-") and httpx.URL(settings.model_base_url).host == "api.deepseek.com":
            raise ValueError("GLM 模型不能使用 DeepSeek 官方地址，请将 RESEARCH_MODEL_BASE_URL 设置为 https://open.bigmodel.cn/api/paas/v4")
        self.settings = settings
        glm=settings.model.lower().startswith('glm-') and httpx.URL(settings.model_base_url).host=='open.bigmodel.cn'
        interval=settings.model_min_interval_seconds
        cooldown=settings.model_rate_limit_cooldown_seconds
        self.rate_cooldown=cooldown if cooldown is not None else (30.0 if glm else 0.0)
        self.model_gate=ModelGate(settings.model_pool()[1],interval if interval is not None else (1.0 if glm else 0.0))
        # 生产环境可沿用代理设置，模拟联调可以直接传入 HTTP transport。
        self.client = httpx.Client(timeout=settings.provider_timeout, follow_redirects=False, transport=transport)
        self.mcp_search = None
        if settings.mcp_server_url:
            endpoint=settings.mcp_server_url.get_secret_value()
            key=settings.mcp_api_key
            if key is None and httpx.URL(endpoint).host=='mcp.tavily.com':key=settings.tavily_api_key
            client=MCPClient(endpoint,api_key=key.get_secret_value() if key else None,timeout=settings.mcp_timeout)
            self.mcp_search=MCPSearch(client,self._pages,search_tool=settings.mcp_search_tool,
                extract_tool=settings.mcp_extract_tool,extract_enabled=settings.mcp_extract_enabled,
                batch_size=settings.mcp_extract_batch_size)
        self.extract_batch_size=settings.mcp_extract_batch_size


    def close(self):
        if getattr(self, "fallback", None):
            self.fallback.close()
        self.client.close()

    def attach_database(self, database):
        if getattr(self, "fallback", None):
            self.fallback.attach_database(database)
        from ..persistence.provider_limits import ProviderLimits
        self.model_gate.backend=ProviderLimits(database,self.settings,self.model_gate.interval)

    def _post(self, url: str, payload: dict, key: str) -> dict:
        try:
            timeout = _request_timeout.get()
            options = {"timeout": min(timeout, self.settings.provider_timeout)} if timeout else {}
            response = self.client.post(url, json=payload, headers={"Authorization": f"Bearer {key}"}, **options)
            response.raise_for_status()
            body = response.json()
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            service = "模型服务"
            hint = "，请检查该服务的 API Key" if status == 401 else ""
            retry_after = None
            raw_retry = error.response.headers.get('Retry-After')
            if raw_retry:
                try:
                    retry_after = max(0, float(raw_retry))
                except ValueError:
                    try:
                        retry_after = max(0, (parsedate_to_datetime(raw_retry) - datetime.now(UTC)).total_seconds())
                    except (ValueError, TypeError, OverflowError):
                        pass
            code=None
            try:
                detail=error.response.json().get('error',{})
                value=str(detail.get('code','')) if isinstance(detail,dict) else ''
                if re.fullmatch(r'[a-zA-Z0-9_-]{1,60}',value):code=value
            except (ValueError,AttributeError):pass
            if status==429 and service=='模型服务':
                retry_after=max(retry_after or 0,self.rate_cooldown)
                self.model_gate.defer(retry_after)
            raise ProviderError(f"{service}返回 HTTP {status}{hint}",
                                retryable=status == 429 or status >= 500,
                                usage=(0, 0) if status in {400, 401, 402, 403, 404, 413, 422, 429} else None,
                                status_code=status, retry_after=retry_after,provider_code=code) from error
        except httpx.RequestError as error:
            raise ProviderError("服务连接失败或超时", retryable=True) from error
        except ValueError as error:
            raise ProviderError("服务返回的 JSON 无法解析") from error
        if not isinstance(body, dict):
            raise ProviderError("服务响应格式错误")
        return body

    @contextmanager
    def timeout_scope(self, seconds):
        token = _request_timeout.set(seconds)
        try:
            yield
        finally:
            _request_timeout.reset(token)

    @contextmanager
    def length_recovery(self, expanded):
        token = _length_recovery.set(expanded)
        try:
            yield
        finally:
            _length_recovery.reset(token)

    def model_slot(self, check=None):
        return self.model_gate.slot(check)

    def prepare_model_call(self):
        self.model_gate.prepare()

    def ask(self, purpose: str, instruction: str, data: dict, schema: dict, max_output: int) -> ModelReply:
        with self.model_slot():
            self.model_gate.consume()
            return self._ask(purpose,instruction,data,schema,max_output)

    def _ask(self, purpose: str, instruction: str, data: dict, schema: dict, max_output: int) -> ModelReply:
        request = {
            "model": self.settings.model,
            self.settings.model_token_parameter: max_output,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": instruction + "\n仅返回符合这个 JSON Schema 的 JSON 对象，不要包含 Markdown 或额外说明。\n" + json.dumps(schema, ensure_ascii=False)},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
            ],
        }
        level = _research_level.get()
        if level is not None:
            from ..services.research_modes import parameters
            body, _ = parameters(self.settings, level, purpose, recovery=_length_recovery.get())
            request.update(body)
        elif self.settings.model_thinking != "auto":
            request["thinking"] = {"type": self.settings.model_thinking}
        response = self._post(self.settings.model_base_url.rstrip("/") + "/chat/completions",
                              request, self.settings.model_api_key.get_secret_value())
        usage = response.get("usage")
        counts = (usage.get("prompt_tokens"), usage.get("completion_tokens")) if isinstance(usage, dict) else ()
        usage = counts if counts and all(type(n) is int and n >= 0 for n in counts) else None
        try:
            choice = response["choices"][0]
            message = choice["message"]
            content = message.get("content")
            finish_reason = choice.get("finish_reason")
        except (KeyError, IndexError, TypeError, AttributeError) as error:
            raise ProviderError("模型响应缺少有效的 choices/message", retryable=True, usage=usage) from error
        # Log response metadata only; credentials, source text, and reasoning stay private.
        if finish_reason == "length":
            log.warning("Model output truncated: purpose=%s max_output=%s", purpose, max_output)
            raise ProviderError(f"单次模型输出达到请求上限（{max_output:,} Token），或超出模型上下文容量，"
                                "JSON 可能被截断；这不是调研累计用量上限。"
                                "可调整 RESEARCH_MODEL_MAX_OUTPUT_TOKENS，额度不能超过供应商支持的最大值。",
                                usage=usage, provider_code="output_length")
        if finish_reason == "content_filter":
            raise ProviderError("模型服务拦截了本次输出，请调整调研问题", usage=usage)
        if not isinstance(content, str) or not content.strip():
            log.warning("Model returned blank content: purpose=%s finish_reason=%s", purpose, finish_reason)
            raise ProviderError("模型返回了空的 JSON 内容", retryable=True, usage=usage)
        try:
            payload = json.loads(content)
        except ValueError as error:
            log.warning("Model returned invalid JSON: purpose=%s finish_reason=%s", purpose, finish_reason)
            raise ProviderError("模型没有返回可解析的 JSON 对象", retryable=True, usage=usage) from error
        if not isinstance(payload, dict):
            raise ProviderError("模型返回值需要是 JSON 对象", retryable=True, usage=usage)
        return ModelReply(payload, usage)

    def search(self, query: str) -> list[SearchHit]:
        if self.mcp_search is None:
            raise ProviderError(
                "联网调研需要配置 RESEARCH_MCP_SERVER_URL（Streamable HTTP）"
            )

        return self.mcp_search.search(query)

    def extract(self, hits: list[SearchHit]) -> list[SearchHit]:
        if self.mcp_search is None:
            raise ProviderError(
                "正文提取需要配置 RESEARCH_MCP_SERVER_URL（Streamable HTTP）"
            )

        return self.mcp_search.extract(hits)

    def _pages(self, response: dict) -> list[SearchHit]:
        pages = []
        urls = TypeAdapter(HttpUrl)
        rows = response.get("results")
        if not isinstance(rows, list):
            raise ProviderError("检索响应缺少有效结果列表")
        for row in rows[:8]:
            if not isinstance(row, dict):
                continue
            try:
                url = str(urls.validate_python(row.get("url")))
            except ValidationError:
                continue
            # 只把正文交给取证节点，搜索摘要用来发现来源。
            raw = row.get("raw_content")
            title = row.get("title")
            published = row.get("published_date")
            published_on = publication_date(published if isinstance(published, str) else None,
                                            raw if isinstance(raw, str) else '')
            # Search snippets are discovery hints. Only retained body text can be cited.
            pages.append(SearchHit(
                url=url, title=(title.strip()[:250] if isinstance(title, str) and title.strip() else url),
                text=raw[:120_000] if isinstance(raw, str) else "",
                published_on=published_on,
            ))
        return pages

    def embed(self, text: str) -> list[float] | None:
        if not self.settings.embeddings_model:
            return None
        result = self._post(self.settings.model_base_url.rstrip("/") + "/embeddings", {
            "model": self.settings.embeddings_model, "input": text[:2400], "dimensions": 384,
        }, self.settings.model_api_key.get_secret_value())
        try:
            vector = result["data"][0]["embedding"]
            if len(vector) == 384 and all(math.isfinite(value) for value in vector) and any(vector):
                return vector
        except (KeyError, IndexError, TypeError, ValueError):
            pass
        raise ProviderError("向量接口需要返回有效的 384 维向量")
