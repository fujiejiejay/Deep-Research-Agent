"""Receipted usage and per-stage statistics, independent of budget reservations."""
from collections import defaultdict
from ..persistence.records import RunRecord


def usage_summary(record: RunRecord) -> dict:
    stages = defaultdict(lambda: {'calls': 0, 'failures': 0, 'input_tokens': 0,
                                  'output_tokens': 0, 'seconds': 0.0,'wait_seconds':0.0,'http_seconds':0.0,'validation_seconds':0.0,'provider_retries':0,'schema_retries':0})
    for call in record.model_calls:
        row = stages[call.purpose]
        row['calls'] += 1
        row['failures'] += call.status in {'failed', 'invalid', 'unknown'}
        row['input_tokens'] += call.input_tokens or 0
        row['output_tokens'] += call.output_tokens or 0
        row['seconds'] = round(row['seconds'] + call.duration_seconds, 3)
        for field in ['wait_seconds','http_seconds','validation_seconds']:
            row[field]=round(row[field]+getattr(call,field),3)
        row['provider_retries']+=call.retry_kind=='provider'
        row['schema_retries']+=call.retry_kind=='schema'
    confirmed = record.confirmed_input_tokens + record.confirmed_output_tokens
    legacy = record.usage_version < 2
    return {'tokens': record.charged_tokens if legacy else confirmed,
            'confirmed_tokens': None if legacy else confirmed,
            'reserved_tokens': record.active_reserved_tokens,
            'unknown_tokens': record.charged_tokens if legacy and not record.token_usage_complete else record.unknown_tokens,
            'budget_tokens': record.charged_tokens, 'searches': record.charged_searches,
            'model_usd': str(record.charged_model_usd) if record.cost_configured else None,
            'estimated': legacy or not record.token_usage_complete, 'legacy_accounting': legacy,
            'stages': dict(stages)}
