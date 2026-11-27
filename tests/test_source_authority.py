"""Source authority tiers used to weigh verification."""
from unittest import TestCase

from deep_research.services.sources import source_authority


class SourceAuthorityTests(TestCase):
    def test_official_domains(self):
        self.assertEqual(source_authority('https://www.gov.cn/zhengce/1.html'), 'official')
        self.assertEqual(source_authority('https://www.miit.gov.cn/x.html'), 'official')
        self.assertEqual(source_authority('https://sz.gov.cn/xxgk/1.html'), 'official')

    def test_media_domains(self):
        self.assertEqual(source_authority('https://paper.people.com.cn/rmrb/1.html'), 'media')
        self.assertEqual(source_authority('https://www.xinhuanet.com/politics/1.html'), 'media')
        self.assertEqual(source_authority('https://m.36kr.com/p/123'), 'media')

    def test_web_domains(self):
        self.assertEqual(source_authority('https://blog.example.com/post'), 'web')
        self.assertEqual(source_authority('https://unknown-site.io/a'), 'web')
