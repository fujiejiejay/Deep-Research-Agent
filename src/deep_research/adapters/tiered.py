"""Route model calls to low/medium/high tiers by purpose.

Backward compatible: when no `model_low/medium/high` is configured, the worker
keeps using a single LiveProvider.
"""
from .providers import LiveProvider

PURPOSE_TIERS = {
    "compress": "low",
    "mode_select": "low",
    "final_review": "high",
    "follow_up": "low",
    "brief": "low",
    "extract": "low",
    "plan": "medium",
    "replan": "medium",
    # One call both chooses the researcher action and writes the search query.
    "query": "medium",
    "verify": "high",
    "synthesize": "high",
    "grounding": "high",
    "compose": "high",
}


class TieredProvider:
    def __init__(self, settings, transport=None):
        models = {tier: settings.tier_model(tier) for tier in ("low", "medium", "high")}
        if not any(models.values()):
            raise ValueError("模型分级需要至少配置一个 model_low/medium/high")
        primary_tier = "medium" if models["medium"] else ("high" if models["high"] else "low")
        self.tiers = {}
        for tier in ("low", "medium", "high"):
            if not models[tier]:
                continue
            clone = settings.model_copy(update={
                "model": models[tier],
                "model_thinking": settings.tier_thinking(tier),
                # Only the primary tier owns the MCP connection.
                "mcp_server_url": settings.mcp_server_url if tier == primary_tier else None,
            })
            self.tiers[tier] = LiveProvider(clone, transport=transport)
        self.primary = self.tiers[primary_tier]
        self.settings = settings
        self.extract_batch_size = self.primary.extract_batch_size

    def for_purpose(self, purpose: str) -> LiveProvider:
        return self.tiers.get(PURPOSE_TIERS.get(purpose, "medium"), self.primary)

    def for_research(self, purpose, depth):
        if depth in {"quick", "standard", "deep"}:
            if purpose == "query" or (depth != "deep" and purpose in {"plan", "replan"}):
                return self.tiers.get("low", self.primary)
            if depth == "quick" and purpose in {"verify", "synthesize", "compose", "grounding"}:
                return self.tiers.get("low", self.primary)
            if depth == "deep" and purpose in {"plan", "replan"}:
                return self.tiers.get("high", self.primary)
        return self.for_purpose(purpose)

    def ask(self, purpose, instruction, data, schema, max_output):
        return self.for_purpose(purpose).ask(purpose, instruction, data, schema, max_output)

    def search(self, query):
        return self.primary.search(query)

    def extract(self, hits):
        return self.primary.extract(hits)

    def embed(self, text):
        return self.primary.embed(text)

    def close(self):
        for provider in self.tiers.values():
            provider.close()

    def attach_database(self, database):
        for provider in self.tiers.values():
            provider.attach_database(database)
