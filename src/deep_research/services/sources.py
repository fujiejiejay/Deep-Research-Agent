"""Document identity and offset-preserving passage retrieval without extra model calls."""
import re
from dataclasses import dataclass
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from hashlib import sha256
from urllib.parse import unquote, urlsplit, urlunsplit
from uuid import UUID, uuid5

from ..persistence.memory import terms


def normalized_query(query: str) -> str:
    return re.sub(r'[^\w+#.%-]+', ' ', query.casefold()).strip().rstrip('.')


def source_snapshot_id(run_id: UUID, url: str, text: str) -> UUID:
    """快照 ID 由 URL 与清洗后正文的哈希决定；同 URL 同正文在一个运行内复用同一快照。"""
    digest = sha256(text.strip().encode()).hexdigest()
    return uuid5(run_id, f"{url}|{digest}")


_OFFICIAL_SUFFIXES = ('gov.cn', '.gov', '.mil', 'edu.cn', 'ac.cn')
_MEDIA_SUFFIXES = (
    'people.com.cn', 'xinhuanet.com', 'news.cn', 'cctv.com', 'chinanews.com.cn',
    'ce.cn', 'stdaily.com', 'caixin.com', 'thepaper.cn', 'cls.cn', 'yicai.com',
    '21jingji.com', 'eeo.com.cn', 'chinadaily.com.cn', '36kr.com', 'guancha.cn',
    'bjd.com.cn', 'jfdaily.com', 'jiemian.com', 'stcn.com',
)


def source_authority(url: str) -> str:
    """Rough source tier used to weigh verification, without a per-source schema field."""
    host = (urlsplit(url).hostname or '').lower()
    if host.startswith('www.'):
        host = host[4:]
    if host.endswith(_OFFICIAL_SUFFIXES):
        return 'official'
    if host in _MEDIA_SUFFIXES or any(host.endswith(suffix) for suffix in _MEDIA_SUFFIXES):
        return 'media'
    return 'web'


def document_identity(url: str, title: str = '') -> str:
    value = unquote(url).lower()
    arxiv = re.search(r'(?:arxiv\.org/(?:abs|pdf|html)/|arxiv[:\s]+)(\d{4}\.\d{4,5}|[a-z.-]+/\d{7})(?:v\d+)?', value)
    if arxiv:
        return 'arxiv:' + arxiv.group(1)
    doi = re.search(r'10\.\d{4,9}/[^\s?#<>]+', value)
    if doi:
        return 'doi:' + doi.group(0).rstrip('/.)')
    # A matching substantive title groups mirrors; short generic titles use URL identity.
    normalized = ''.join(re.findall(r'[a-z0-9\u3400-\u9fff]+', title.casefold()))
    if len(normalized) >= 24:
        return 'title:' + normalized
    parsed = urlsplit(value)
    return 'url:' + urlunsplit((parsed.scheme, parsed.netloc.removeprefix('www.'), parsed.path.rstrip('/'), '', ''))


def publication_date(value: str | None, text: str = '') -> date | None:
    if value:
        try:
            return date.fromisoformat(value[:10])
        except ValueError:
            try:
                return parsedate_to_datetime(value).date()
            except (ValueError, TypeError, OverflowError):
                pass
    # Only labelled publication dates are inferred; arbitrary experimental dates are not.
    match = re.search(r'(?:datePublished|published(?:\s+on)?|submitted(?:\s+on)?|发表日期|发布日期)[\s:"=]+(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})', text[:12000], re.I)
    if match:
        try:
            return date(*map(int, match.groups()))
        except ValueError:
            pass
    english = re.search(r'(?:published(?:\s+on)?|submitted(?:\s+on)?)[\s:]+(\d{1,2}\s+[A-Za-z]+\s+\d{4}|[A-Za-z]+\s+\d{1,2},?\s+\d{4})', text[:12000], re.I)
    if english:
        for pattern in ('%d %b %Y', '%d %B %Y', '%B %d, %Y', '%B %d %Y', '%b %d, %Y'):
            try:
                return datetime.strptime(english.group(1), pattern).date()
            except ValueError:
                continue
    return None


@dataclass(frozen=True)
class Passage:
    start: int
    end: int
    text: str


def select_passages(text: str, question: str, excluded: set[str], source_id: str,
                    limit: int = 3) -> list[Passage]:
    query = terms(question)
    rows = []
    width, overlap = 1500, 450  # Covers the maximum 420-character quotation across boundaries.
    for start in range(0, len(text), width - overlap):
        end = min(len(text), start + width)
        key = f'{source_id}:{start}:{end}'
        if key in excluded:
            continue
        body = text[start:end]
        tokens = terms(body)
        score = len(tokens & query)
        if re.search(r'(?im)^#{0,4}\s*(?:results|experiments|evaluation|conclusion|实验|结果|评估)', body):
            score += 1
        # Penalize navigation-heavy blocks while retaining original text and offsets.
        score -= min(3, len(re.findall(r'\]\(https?://', body)) // 8)
        rows.append((score, start, Passage(start, end, body)))
        if end == len(text):
            break
    chosen = sorted(rows, key=lambda row: (-row[0], row[1]))[:limit]
    return [row[2] for row in sorted(chosen, key=lambda row: row[1])]
