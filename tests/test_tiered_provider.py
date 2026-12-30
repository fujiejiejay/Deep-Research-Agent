"""Purpose-to-tier routing for the optional low/medium/high model setup."""
from unittest import TestCase

from deep_research.adapters.tiered import PURPOSE_TIERS, TieredProvider
from deep_research.bootstrap import provider_for
from deep_research.settings import Settings


class FakeProvider:
    def __init__(self, name):
        self.name = name


class TieredProviderTests(TestCase):
    def provider(self):
        provider = TieredProvider.__new__(TieredProvider)
        provider.tiers = {name: FakeProvider(name) for name in ("low", "medium", "high")}
        provider.primary = provider.tiers["medium"]
        return provider

    def test_purpose_mapping(self):
        provider = self.provider()
        self.assertIs(provider.for_purpose("follow_up"), provider.tiers["low"])
        self.assertIs(provider.for_purpose("brief"), provider.tiers["low"])
        self.assertIs(provider.for_purpose("extract"), provider.tiers["low"])
        self.assertIs(provider.for_purpose("plan"), provider.tiers["medium"])
        self.assertIs(provider.for_purpose("replan"), provider.tiers["medium"])
        self.assertIs(provider.for_purpose("query"), provider.tiers["medium"])
        self.assertIs(provider.for_purpose("verify"), provider.tiers["high"])
        self.assertIs(provider.for_purpose("synthesize"), provider.tiers["high"])
        self.assertIs(provider.for_purpose("grounding"), provider.tiers["high"])
        self.assertIs(provider.for_purpose("compose"), provider.tiers["high"])

    def test_unknown_purpose_uses_primary(self):
        provider = self.provider()
        self.assertIs(provider.for_purpose("something_new"), provider.tiers["medium"])

    def test_mapping_covers_every_known_purpose(self):
        self.assertEqual(set(PURPOSE_TIERS), {
            "compress", "mode_select", "final_review", "follow_up", "brief", "extract", "plan", "replan", "query",
            "verify", "synthesize", "grounding", "compose",
        })

    def test_provider_for_builds_tiered_provider_when_configured(self):
        settings = Settings(_env_file=None, model="glm-4.7", model_api_key="fake",
                            model_low="glm-5.3-flash", model_medium="glm-4.7", model_high="glm-5.4")
        provider = provider_for(settings)
        try:
            self.assertIsInstance(provider, TieredProvider)
            self.assertEqual(provider.tiers["low"].settings.model, "glm-5.3-flash")
            self.assertEqual(provider.tiers["high"].settings.model, "glm-5.4")
        finally:
            provider.close()
