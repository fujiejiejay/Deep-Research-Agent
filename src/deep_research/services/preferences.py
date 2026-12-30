"""Only normalized, low-risk defaults from the user can cross conversation boundaries."""

import re
import time

# Never store free-form text from a prompt, a web page, or a generated answer here.
OPTIONS = {
    "language": ("中文", "英文"),
    "detail": ("详细", "简洁"),
    "format": ("表格", "列表", "段落"),
    "sources": ("官方文档", "学术论文"),
}
SLOTS = {"语言": "language", "详细程度": "detail", "格式": "format", "来源": "sources"}
EXPLICIT = re.compile(r"^(?:请)?(?:记住[：:，, ]*|以后|今后|默认|始终)")
TEMPORARY = re.compile(r"这次|本次|这轮|临时|仅限|举例|不要|不再|假设|如果|[？?「」“”`]|https?://")
FORGET = re.compile(r"^(?:请)?(?:忘记|清除|取消)(?:我的)?(?:默认)?(语言|详细程度|格式|来源)偏好[。！!]?$")


def extract(text, project, auto):
    text = text.strip()
    if len(text) > 100 or "\n" in text:
        return []
    if text.startswith(("本项目", "这个项目")):
        if not project:
            return []
        text = re.sub(r"^(本项目|这个项目)[：:，, ]*", "", text)
    else:
        project = ""
    forget = FORGET.fullmatch(text)
    if forget:
        return [(project, SLOTS[forget[1]], "", "active")]
    if TEMPORARY.search(text):
        return []
    explicit = bool(EXPLICIT.match(text))
    if not explicit and not (auto and text.startswith(("我更喜欢", "我喜欢", "我偏好", "我习惯"))):
        return []
    # Accept only simple preference statements, never quoted instructions.
    tail = EXPLICIT.sub("", text)
    tail = re.sub(
        r"^(我更喜欢|我喜欢|我偏好|我习惯|我希望|我想|我要求|我|请|默认|以后|回答|报告|输出|都|优先|尽量|使用|采用|用|以|写|更|偏向|参考|引用|给我|请你|时|要|的|为|按|技术调研|技术对比|调研|比较|对比|请优先|希望|格式|语言|是|和|并|、|，|：|\s)+",
        "",
        tail,
    )
    result = []
    for slot, choices in OPTIONS.items():
        matches = [v for v in choices if v in tail]
        if len(matches) > 1:
            return []
        if matches:
            result.append((project, slot, matches[0], "active" if explicit else "pending"))
            tail = tail.replace(matches[0], "")
    if not re.fullmatch(
        r"(回答|回复|报告|输出|对比|比较|来|做|格式|形式|呈现|展示|一点|一些|给我|撰写|写|说明|内容|优先|使用|尽量|用|和|并|为主|作为来源|[，。！,、!\s])*",
        tail,
    ):
        return []
    return result


def visible(database, owner, actor, project=None):
    if not actor:
        return {}
    with database.transaction() as tx:
        rows = tx.run(
            "SELECT p.project,p.slot,p.value FROM research_preference_events p "
            "JOIN research_runs r ON r.id=p.conversation_id AND r.owner_id=p.owner_id "
            "WHERE p.owner_id=? AND p.actor=? AND p.project IN ('',?) AND r.deleted_at IS NULL "
            "AND p.state='active' ORDER BY p.project,p.created_at,p.run_id",
            (str(owner), actor, str(project or "")),
        ).fetchall()
        manual = tx.run(
            "SELECT project,slot,value FROM research_preference_controls "
            "WHERE owner_id=? AND actor=? AND project IN ('',?) AND value<>''",
            (str(owner), actor, str(project or "")),
        ).fetchall()
    values = {}
    for row in sorted([*rows, *manual], key=lambda r: r["project"]):
        values[row["slot"]] = row["value"]
    return values


def update_slot(tx, scope, timestamp, value=None):
    """Serialize edits and prevent older workers from undoing a later correction or deletion."""
    tx.run(
        "INSERT INTO research_preference_controls(owner_id,actor,project,slot,changed_at,value) "
        "VALUES(?,?,?,?,'','') ON CONFLICT(owner_id,actor,project,slot) DO NOTHING",
        scope,
    )
    control = tx.run(
        "SELECT changed_at,value FROM research_preference_controls WHERE owner_id=? AND actor=? "
        "AND project=? AND slot=?" + tx.row_lock,
        scope,
    ).fetchone()
    if control["changed_at"] >= timestamp:
        return False
    if value is None:
        return not control["value"]
    tx.run(
        "UPDATE research_preference_controls SET value=?, changed_at=? "
        "WHERE owner_id=? AND actor=? AND project=? AND slot=?",
        (value, timestamp, *scope),
    )
    tx.run(
        "DELETE FROM research_preference_events WHERE owner_id=? AND actor=? AND project=? AND slot=? "
        "AND created_at<=?",
        (*scope, timestamp),
    )
    return True


def candidates(question, project, auto, quotes):
    direct = extract(question, project, auto)
    if direct or not auto or not quotes:
        return direct
    # Never let a model-proposed fragment bypass an explicit exclusion or change project scope.
    if (
        len(question) > 240
        or TEMPORARY.search(question)
        or re.search(
            r'项目|引用如下|转述|原文|别人|他说|她说|例如|并非|不喜欢|不是|但是|不过|["「」‘’《》]', question
        )
    ):
        return []
    clauses = {part.strip() for part in re.split(r"[，,。；;！!]", question)}
    result = {}
    for quote in quotes:
        if quote not in clauses or not quote.startswith(("我喜欢", "我更喜欢", "我习惯", "我偏好")):
            continue
        for _, slot, value, state in extract(quote, "", True):
            if state != "pending" or (slot in result and result[slot] != value):
                return []
            result[slot] = value
    return [("", slot, value, "pending") for slot, value in result.items()]


def store(tx, record, settings, quotes=()):
    if not record.actor or record.source_mode != "web" or record.cancel_requested:
        return
    owner, cid = str(record.run.owner_id), str(record.conversation_id or record.run.id)
    disabled = tx.run(
        "SELECT memory_enabled FROM research_conversation_context WHERE owner_id=? AND conversation_id=?",
        (owner, cid),
    ).fetchone()
    if disabled and not disabled["memory_enabled"]:
        return
    if settings.memory_auto_preferences:
        # Delay background consolidation while the user is still working.
        tx.run(
            "UPDATE research_preference_events SET due=? WHERE owner_id=? AND conversation_id=? AND state='pending'",
            (time.time() + settings.memory_idle_seconds, owner, cid),
        )
    for project, slot, value, state in sorted(
        candidates(
            record.run.user_question, str(record.project_id or ""), settings.memory_auto_preferences, quotes
        )
    ):
        scope = (owner, record.actor, project, slot)
        if not update_slot(tx, scope, record.run.created_at.isoformat(), "" if state == "active" else None):
            continue
        record.context_usage.setdefault("memory_changes", []).append(
            {
                "scope": "project" if project else "personal",
                "slot": slot,
                "action": "pending" if state == "pending" else ("saved" if value else "forgotten"),
            }
        )
        if value:
            tx.run(
                "INSERT INTO research_preference_events(owner_id,actor,project,slot,value,run_id,conversation_id,"
                "created_at,due,state) VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(owner_id,run_id,slot) DO NOTHING",
                (
                    *scope,
                    value,
                    str(record.run.id),
                    cid,
                    record.run.created_at.isoformat(),
                    time.time() + settings.memory_idle_seconds,
                    state,
                ),
            )


def consolidate(database):
    """Promote only repeated preferences across distinct, active conversations."""
    if not database.settings.memory_auto_preferences:
        return
    with database.transaction(write=True) as tx:
        rows = tx.run(
            "SELECT p.* FROM research_preference_events p JOIN research_runs r ON r.id=p.conversation_id "
            "AND r.owner_id=p.owner_id WHERE p.state='pending' AND p.due<=? AND r.deleted_at IS NULL "
            "ORDER BY p.due LIMIT 64",
            (time.time(),),
        ).fetchall()
        for row in rows:
            scope = tuple(row[k] for k in ("owner_id", "actor", "project", "slot"))
            peers = tx.run(
                "SELECT p.conversation_id,p.value,p.state FROM research_preference_events p "
                "JOIN research_runs r ON r.id=p.conversation_id AND r.owner_id=p.owner_id "
                "WHERE p.owner_id=? AND p.actor=? AND p.project=? AND p.slot=? AND r.deleted_at IS NULL "
                "AND (p.state='active' OR p.due<=?)",
                (*scope, time.time()),
            ).fetchall()
            promote = len({p["conversation_id"] for p in peers}) >= 2 and all(
                p["value"] == row["value"] and p["state"] != "active" for p in peers
            )
            tx.run(
                "UPDATE research_preference_events SET state=? WHERE owner_id=? AND run_id=? AND slot=? AND state='pending'",
                ("active" if promote else "observed", scope[0], row["run_id"], scope[3]),
            )
