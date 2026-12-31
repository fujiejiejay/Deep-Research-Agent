"""Leave room for verification, composition and grounding inside existing hard limits."""
from .control import elapsed

# Bounds include reasoning tokens. A single length retry can expand within the provider cap.
OUTPUTS = {
    "brief": (1024, 1536, 2048), "plan": (3072, 4096, 8192),
    "query": (1024, 1536, 2048), "extract": (4096, 6144, 8192),
    "verify": (4096, 8192, 10240), "replan": (2048, 3072, 4096),
    "synthesize": (4096, 8192, 10240), "compose": (6144, 10240, 12288),
    "grounding": (2048, 4096, 6144), "final_review": (4096, 6144, 8192),
}
LEVEL = {"quick": 0, "standard": 1, "deep": 2}


def output_cap(record, purpose, maximum, data, expanded=False):
    if not record.research_mode or purpose not in OUTPUTS:
        return maximum
    target = OUTPUTS[purpose][LEVEL.get(record.depth, 1)]
    if purpose == "verify":
        target = max(target, len(data.get("findings", ())) * 900)
    return min(maximum, target * (2 if expanded else 1))


def time_left(record, purpose):
    limit = record.run.budget.max_elapsed_seconds
    if limit is None:
        return None
    fraction = 1.0
    if record.research_mode and record.plans:
        if purpose in {"query", "extract", "replan", "collect"}:
            fraction = .75
        elif purpose in {"verify", "synthesize"}:
            fraction = .84
        elif purpose == "compose":
            fraction = .95
    base = getattr(record, "resume_elapsed", 0)
    return base + (limit - base) * fraction - elapsed(record)


def closing(record, purpose="collect", tokens=0, cost=0):
    if not record.research_mode or not record.plans:
        return False
    left = time_left(record, purpose)
    if left is not None and left <= 0:
        return True
    if purpose not in {"query", "extract", "replan", "collect", "verify", "synthesize"}:
        return False
    budget = record.run.budget
    # Preserve the first attempt. A tiny explicit budget might only fund fact verification.
    reserve = 2 if purpose == "verify" else 3
    if budget.max_model_calls - getattr(record, "resume_calls", 0) >= 7 and len(record.model_calls) >= budget.max_model_calls - reserve:
        return True
    if not record.claims and (purpose == "verify" or not record.evidence):
        return False
    if budget.max_model_tokens and (record.charged_tokens + tokens) * 5 > budget.max_model_tokens * 4 + record.resume_tokens:
        return True
    return bool(budget.max_model_cost_usd and
                (record.charged_model_usd + cost) * 5 > budget.max_model_cost_usd * 4 + record.resume_cost)
