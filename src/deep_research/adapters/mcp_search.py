# adapters/mcp_search.py

import json
import re
import time
from collections.abc import Callable

from .mcp_client import MCPClient, MCPClientError
from .errors import ProviderError
from ..persistence.records import SearchHit


class MCPSearch:

    def __init__(
        self,
        client: MCPClient,
        parse_pages: Callable, *, search_tool: str = 'tavily_search', extract_tool: str = 'tavily_extract',
        extract_enabled: bool = True, batch_size: int = 1
    ):
        self.client = client

        # 复用原有 LiveProvider._pages()
        self.parse_pages = parse_pages
        self.search_tool=search_tool;self.extract_tool=extract_tool
        self.extract_enabled=extract_enabled;self.batch_size=batch_size

    def _call(self, name: str, arguments: dict):
        """转换为项目已有的 ProviderError，并对可恢复错误做有限退避重试。"""

        last = None
        for attempt in range(3):
            try:
                return self.client.call_tool(name, arguments)
            except MCPClientError as error:
                last = error
                if not error.retryable or attempt == 2:
                    break
                delay = error.retry_after if error.retry_after is not None and 0 <= error.retry_after <= 30 else min(2 ** attempt, 8)
                time.sleep(delay)
        raise ProviderError(
            str(last),
            retryable=last.retryable,
            status_code=last.status_code, retry_after=last.retry_after
        ) from last

    @staticmethod
    def _structured_data(result):
        """尝试读取结构化 JSON 数据。"""

        data = getattr(result,'structuredContent',None)

        if isinstance(data, dict):
            if isinstance(data.get("results"), list):
                return data

        for item in getattr(result,'content',[]):

            if getattr(item, "type", None) != "text":
                continue

            try:
                data = json.loads(item.text)
            except (ValueError, TypeError):
                continue

            if isinstance(data, dict):
                if isinstance(data.get("results"), list):
                    return data

        return None

    @staticmethod
    def _parse_extract_text(text: str) -> dict:
        """解析单个网页的 MCP 正文提取结果。"""

        text=text.replace('\r\n','\n')
        header = "Detailed Results:"

        if header not in text:
            raise ProviderError(
                "无法识别 MCP 正文提取结果"
            )

        body = text.split(header, 1)[1].lstrip()

        if not body:
            return {"results": []}
        # Only a single requested URL is accepted for legacy human-readable output.
        # Never concatenate several page bodies and attribute all of them to one URL.
        if len(re.findall(r'^URL: https?://[^\s]+[ \t]*$',body,re.M))!=1:
            raise ProviderError('MCP 文本正文的页面边界不明确；请使用结构化响应')

        pattern = re.compile(
            r"^(?:Title: (?P<title>[^\n]*)\n)?"
            r"(?:ID: [^\n]*\n)?"
            r"URL: (?P<url>https?://[^\s]+)\n"
            r"Raw Content: (?P<content>[\s\S]*)$"
        )

        match = pattern.match(body)

        if not match:
            raise ProviderError(
                "MCP 正文格式解析失败"
            )

        return {
            "results": [
                {
                    "url": match.group("url"),
                    "title": match.group("title") or "",
                    "raw_content": match.group("content")
                }
            ]
        }

    @staticmethod
    def _text(result) -> str:
        """获取 MCP 返回的文本内容。"""

        return "\n".join(
            item.text
            for item in result.content
            if getattr(item, "type", None) == "text"
        )

    @staticmethod
    def _parse_search_text(text: str) -> dict:
        """解析 Tavily 格式化搜索结果。

        这里只提取标题和 URL，
        不将搜索摘要当作证据正文。
        """

        text=text.replace('\r\n','\n')
        if "Detailed Results:" not in text:
            raise ProviderError(
                "无法识别 MCP 搜索结果格式"
            )

        pattern = re.compile(
            r"^(?:Title: ([^\n]+)\n)?"
            r"(?:ID: [^\n]+\n)?"
            r"URL: (https?://[^\s]+)[ \t]*$",
            re.MULTILINE
        )

        rows = []

        for match in pattern.finditer(text):
            rows.append({
                "title": (match.group(1) or match.group(2)).strip(),
                "url": match.group(2),
                "raw_content": ""
            })

        if not rows and "URL:" in text:
            raise ProviderError(
                "MCP 搜索结果解析失败"
            )

        return {"results": rows}

    def search(self, query: str) -> list[SearchHit]:
        """通过 MCP 执行网页搜索。"""

        result = self._call(
            self.search_tool,
            {
                "query": query[:400],
                "search_depth": "basic",
                "max_results": 5,
                "include_raw_content": not self.extract_enabled
            }
        )

        data = self._structured_data(result)

        if data is None:
            data = self._parse_search_text(
                self._text(result)
            )

        return self.parse_pages(data)

    def extract(self,hits: list[SearchHit]) -> list[SearchHit]:

        if not hits:
            return []

        if not self.extract_enabled:
            raise ProviderError('MCP 正文提取已关闭，搜索结果又没有提供可引用的原文')
        if len(hits)>self.batch_size:
            raise ProviderError(
                "MCP 正文提取批次超过配置上限，请由检索协调器分批提交"
            )


        result = self._call(
            self.extract_tool,
            {
                "urls": [hit.url for hit in hits],
                "format": "markdown",
                "extract_depth": "basic",
                "include_images": False
            }
        )

        data = self._structured_data(result)

        if data is None:
            if len(hits)!=1:
                raise ProviderError('多 URL MCP 提取需要结构化响应，请将 RESEARCH_MCP_EXTRACT_BATCH_SIZE 设为 1')
            data = self._parse_extract_text(
                self._text(result)
            )

        pages = self.parse_pages(data)
        if not pages and data.get('failed_results'):
            raise ProviderError('MCP 服务未能提取这些网页的正文，请检查来源或改用其他资料')
        from urllib.parse import urldefrag
        originals={urldefrag(hit.url)[0]:hit for hit in hits}
        output=[]
        for page in pages:
            hit=originals.get(urldefrag(page.url)[0])
            if hit is None and len(hits)==len(pages)==1:hit=hits[0]
            if hit is not None and page.text.strip():
                output.append(page.model_copy(update={'title':hit.title,'published_on':page.published_on or hit.published_on}))
        return output
