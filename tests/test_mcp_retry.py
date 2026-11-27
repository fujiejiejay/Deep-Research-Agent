"""MCP search calls should retry transient failures with bounded backoff."""
from unittest import TestCase
from unittest.mock import patch

from deep_research.adapters.errors import ProviderError
from deep_research.adapters.mcp_client import MCPClientError
from deep_research.adapters.mcp_search import MCPSearch


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes = outcomes
        self.calls = 0

    def call_tool(self, name, arguments):
        self.calls += 1
        outcome = self.outcomes[min(self.calls - 1, len(self.outcomes) - 1)]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class MCPRetryTests(TestCase):
    def search(self, client):
        return MCPSearch(client, lambda data: [], search_tool='s')

    def test_retries_transient_errors_then_succeeds(self):
        client = FakeClient([MCPClientError('timeout', retryable=True),
                             MCPClientError('timeout', retryable=True), 'ok'])
        with patch('deep_research.adapters.mcp_search.time.sleep') as sleep:
            self.assertEqual(self.search(client)._call('s', {}), 'ok')
        self.assertEqual(client.calls, 3)
        self.assertEqual(sleep.call_count, 2)

    def test_non_retryable_error_fails_immediately(self):
        client = FakeClient([MCPClientError('bad request', retryable=False)])
        with patch('deep_research.adapters.mcp_search.time.sleep') as sleep:
            with self.assertRaises(ProviderError):
                self.search(client)._call('s', {})
        self.assertEqual(client.calls, 1)
        sleep.assert_not_called()

    def test_exhausted_retries_raise_with_retryable_flag(self):
        client = FakeClient([MCPClientError('timeout', retryable=True)] * 3)
        with patch('deep_research.adapters.mcp_search.time.sleep'):
            with self.assertRaises(ProviderError) as caught:
                self.search(client)._call('s', {})
        self.assertTrue(caught.exception.retryable)
        self.assertEqual(client.calls, 3)
