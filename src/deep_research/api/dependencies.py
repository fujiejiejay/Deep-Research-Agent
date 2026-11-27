"""读取进程共享依赖，并为 API 请求确定工作区身份。"""

from secrets import compare_digest

from fastapi import Header, HTTPException, Request

from ..bootstrap import Application


def application(request: Request) -> Application:
    return request.app.state.application


def owner(request: Request, authorization: str | None = Header(default=None)):
    settings = application(request).settings
    expected = settings.api_token
    # 配置工作区令牌后，用 Bearer 请求头进行校验。
    if expected is not None:
        supplied = authorization or ""
        wanted = "Bearer " + expected.get_secret_value()
        if not compare_digest(supplied.encode(), wanted.encode()):
            raise HTTPException(status_code=401, detail="请输入有效的访问令牌")
    return settings.workspace_owner
