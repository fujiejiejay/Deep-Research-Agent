"""Deterministic HTTP responses for exercising the online pipeline without network calls."""
import json
import httpx
from types import SimpleNamespace
from deep_research.adapters.providers import LiveProvider
from deep_research.adapters.mcp_search import MCPSearch

QUESTION = '检查资料中的研究方法与实验依据'
TEXT = 'The study evaluates the method on public benchmark datasets and reports reproducible experimental results.'

def make_provider(settings):
    def handler(request):
        body = json.loads(request.content)
        data = json.loads(body['messages'][1]['content'])
        schema = json.loads(body['messages'][0]['content'].rsplit('\n', 1)[-1])
        keys = schema.get('properties', {})
        if 'verdict' in keys and 'unsupported_claim_ids' in keys:
            payload = {'verdict':'passed'}
        elif 'research_mode' in keys and 'action' not in keys:
            payload = {'research_mode':'standard'}
        elif 'supported' in keys:
            payload = {'supported': True, 'reason': 'Mock evidence supports this answer.'}
        elif 'action' in keys:
            if data['question'].strip() in {'你好', 'hello', 'hi'}:
                payload = {'action': 'answer', 'answer_kind': 'chat', 'answer': '你好！你想聊什么，或调研哪个问题？', 'citation_ids': []}
            elif data.get('research_requested') or data['question'].startswith('新增') or not data.get('context', {}).get('recent_turns'):
                payload = {'action': 'research', 'research_question': data['question']}
            else:
                payload = {'action': 'answer', 'answer': '根据已有研究，方法在公开基准上进行了实验。', 'citation_ids': [data['evidence'][0]['id']] if data['evidence'] else []}
        elif 'tasks' in keys:
            payload = {'tasks': [{'question': '研究方法', 'query': 'research method', 'covers': [0], 'min_sources': 1}]}
        elif 'required_questions' in keys:
            payload = {'question': data['question'], 'required_questions': ['研究方法'], 'report_language': 'zh-CN'}
        elif 'findings' in keys:
            payload = {'findings': [{'requirement_key': data['keys'][0], 'text': TEXT, 'source_id': s['id'], 'quote': TEXT} for s in data['sources']]}
        elif 'claims' in keys:
            payload = {'claims': [{'finding_id': f['id'], 'text': f['text'], 'verdict': 'supported', 'supports': f['evidence_ids'], 'contradicts': [], 'note': 'The quotation supports the finding.'} for f in data['findings']]}
        elif 'summary' in keys:
            refs = [item['ref'] for item in data.get('materials', [])[:2]]
            payload = {'title': '研究方法与实验依据评估',
                       'summary': [{'text': '这些已核验证据共同说明了研究方法和实验依据的主要结论。', 'claim_refs': refs}],
                       'sections': [{'title': '研究方法与依据', 'blocks': [{'text': '现有证据显示该方法在公开基准上进行了可复现的实验评估。', 'claim_refs': refs}]}],
                       'conclusion': [{'text': '总体来看，现有证据支持该方法已经过公开基准上的实验验证。', 'claim_refs': refs}]}
        elif 'points' in keys:
            payload = {'points': []}
        else:
            payload = {'query': data.get('question', 'research') + ' evidence'}
        if 'action' in keys:
            payload['research_mode'] = 'quick' if data['question'].strip() in {'你好','hello','hi'} else 'standard'
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(payload)}}], 'usage': {'prompt_tokens': 20, 'completion_tokens': 10}})
    provider=LiveProvider(settings,transport=httpx.MockTransport(handler))
    class FixtureMCP:
        def call_tool(self,name,arguments):
            urls=arguments.get('urls',['https://example.org/research'])
            data={'results':[{'url':url,'title':'Research methods','raw_content':TEXT,'published_date':'2026-01-01'} for url in urls]}
            return SimpleNamespace(structuredContent=data,content=[],isError=False)
    provider.mcp_search=MCPSearch(FixtureMCP(),provider._pages,batch_size=8)
    provider.extract_batch_size=8
    return provider
