"""读取进程共享依赖，并为 API 请求确定工作区身份。"""

from secrets import compare_digest

from fastapi import Header, HTTPException, Request

from ..bootstrap import Application


def application(request: Request) -> Application:
    return request.app.state.application


def owner(request: Request, authorization: str | None = Header(default=None)):
    settings = application(request).settings
    identity = None
    supplied = (authorization or "").encode()
    for member in settings.members:
        if compare_digest(supplied, ("Bearer " + member.token.get_secret_value()).encode()):
            identity = member.workspace, member.name, member.role
    if not settings.members and (settings.api_token is None or compare_digest(
            supplied, ("Bearer " + settings.api_token.get_secret_value()).encode())):
        identity = settings.workspace_owner, "local", "admin"
    if identity is None:
        raise HTTPException(401, "请输入有效的访问令牌")
    workspace, actor, role = identity
    request.state.role = role
    request.state.actor = actor
    if request.method not in {"GET", "HEAD"}:
        if role == "viewer":
            raise HTTPException(403, "当前成员只有读取权限")
        from uuid import uuid4
        from ..persistence.runs import now
        with application(request).database.transaction(write=True) as tx:
            tx.run("INSERT INTO research_audit(id,owner_id,actor,action,resource,created_at) "
                   "VALUES(?,?,?,?,?,?)", (str(uuid4()), str(workspace), actor, request.method,
                                            request.url.path[:350], now().isoformat()))
    return workspace


def request_identity(key, body, conversation=None):
    if key is None:
        return None
    import hashlib
    import json
    canonical = json.dumps([str(conversation), body.model_dump(mode="json")], sort_keys=True)
    return key, hashlib.sha256(canonical.encode()).hexdigest()
