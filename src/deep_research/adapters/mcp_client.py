# adapters/mcp_client.py

import asyncio
import math
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from contextlib import asynccontextmanager

import httpx


class MCPClientError(Exception):
    """MCP 客户端调用异常。"""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        status_code: int | None = None,
        retry_after: float | None = None
    ):
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code
        self.retry_after = retry_after


class MCPClient:

    def __init__(
        self,
        server_url: str,
        api_key: str | None = None,
        timeout: float = 60
    ):
        url=httpx.URL(server_url)
        embedded=url.params.get('tavilyApiKey') if url.host=='mcp.tavily.com' else None
        if embedded:
            api_key=api_key or embedded
            url=url.copy_remove_param('tavilyApiKey')
        self.server_url = str(url)
        self.timeout = timeout

        self.headers = {}

        if api_key:
            self.headers["Authorization"] = (
                f"Bearer {api_key}"
            )

    @asynccontextmanager
    async def connect(self):
        """建立并初始化 MCP 会话。"""

        try:
            from mcp import ClientSession
            from mcp.client.streamable_http import streamable_http_client
        except ImportError:
            raise MCPClientError('缺少 MCP SDK，请安装项目依赖 mcp>=1.30,<2') from None
        async with httpx.AsyncClient(
            headers=self.headers,
            timeout=self.timeout,
            follow_redirects=False
        ) as client:

            async with streamable_http_client(
                self.server_url,
                http_client=client
            ) as (read, write, _):

                async with ClientSession(
                    read, write, read_timeout_seconds=timedelta(seconds=self.timeout)
                ) as session:

                    await session.initialize()

                    yield session

    async def alist_tools(self):
        """异步获取 MCP Server 的工具列表。"""

        async with self._errors(), asyncio.timeout(self.timeout):
            async with self.connect() as session:

                tools = []
                cursor = None

                seen=set()
                for _ in range(20):
                    result = await session.list_tools(
                        cursor=cursor
                    )
                    tools.extend(result.tools)

                    cursor = result.nextCursor
                    if not cursor:
                        return tools
                    if cursor in seen:raise MCPClientError('MCP 工具列表分页游标重复')
                    seen.add(cursor)
                raise MCPClientError('MCP 工具列表超过分页上限')

    async def acall_tool(
        self,
        name: str,
        arguments: dict
    ):
        """异步调用指定 MCP 工具。"""

        async with self._errors(), asyncio.timeout(self.timeout):
            async with self.connect() as session:

                tools=[];cursor=None;seen=set()
                for _ in range(20):
                    page=await session.list_tools(cursor=cursor);tools.extend(page.tools)
                    cursor=page.nextCursor
                    if not cursor:break
                    if cursor in seen:raise MCPClientError('MCP 工具列表分页游标重复')
                    seen.add(cursor)
                else:raise MCPClientError('MCP 工具列表超过分页上限')
                names={tool.name:tool for tool in tools}
                aliases=[name,name.replace('_','-'),name.replace('-','_')]
                tool=next((names[key] for key in aliases if key in names),None)
                if tool is None:raise MCPClientError('MCP 服务未提供配置的搜索或正文提取工具')
                schema=tool.inputSchema or {};properties=schema.get('properties',{})
                if not isinstance(properties,dict):properties={}
                provided={key:value for key,value in arguments.items() if not properties or key in properties}
                if any(key not in provided for key in schema.get('required',[])):
                    raise MCPClientError('MCP 工具需要适配器未提供的必填参数')
                if any(key in arguments and key not in provided for key in ('query','urls')):
                    raise MCPClientError('MCP 工具输入不兼容 query/urls 协议')
                result = await session.call_tool(
                    name=tool.name, arguments=provided,
                    read_timeout_seconds=timedelta(seconds=self.timeout)
                )

                if result.isError:
                    raise MCPClientError(
                        f"MCP 工具执行失败：{name}"
                    )

                return result

    def list_tools(self):
        """同步获取工具列表。"""

        return self._run(self.alist_tools)

    def call_tool(
        self,
        name: str,
        arguments: dict
    ):
        """同步调用工具，兼容现有 Agent。"""

        return self._run(
            self.acall_tool, name, arguments
        )

    @staticmethod
    def _run(func, *args):
        """提供同步入口及统一异常转换。"""

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise MCPClientError(
                "异步环境中请使用 acall_tool"
            )

        try:
            return asyncio.run(func(*args))

        except Exception as error:
            raise MCPClient._translate(error) from None

    @staticmethod
    @asynccontextmanager
    async def _errors():
        try:yield
        except Exception as error:raise MCPClient._translate(error) from None

    @staticmethod
    def _translate(error: Exception) -> MCPClientError:
        errors=[error];leaves=[]
        while errors:
            current=errors.pop()
            if isinstance(current,ExceptionGroup):errors.extend(current.exceptions)
            else:leaves.append(current)
        for current in leaves:
            if isinstance(current,MCPClientError):return current
        for current in leaves:
            if isinstance(current,httpx.HTTPStatusError):
                status=current.response.status_code;delay=None
                raw=current.response.headers.get('Retry-After')
                if raw:
                    try:delay=max(0,float(raw))
                    except ValueError:
                        try:delay=max(0,(parsedate_to_datetime(raw)-datetime.now(UTC)).total_seconds())
                        except (TypeError,ValueError,OverflowError):pass
                if delay is not None and not math.isfinite(delay):delay=None
                return MCPClientError(f'MCP 工具服务返回 HTTP {status}',retryable=status in {408,429} or status>=500,
                    status_code=status,retry_after=delay)
        if any(isinstance(current,(TimeoutError,httpx.RequestError)) for current in leaves):
            return MCPClientError('MCP 工具服务连接失败或超时',retryable=True)
        if any(getattr(getattr(current,'error',None),'code',None)==-32001 for current in leaves):
            return MCPClientError('MCP 工具响应超时',retryable=True)
        return MCPClientError('MCP 协议或工具响应不符合约定；请检查服务与工具配置')
