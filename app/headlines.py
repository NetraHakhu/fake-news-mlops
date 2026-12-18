"""Fetch and cache public RSS headlines from major newspapers.

Only the headline, a short summary and a link back to the original story are
kept. The feed addresses below are fixed in code, so no user input is ever used
to build a request URL.
"""
import asyncio
import html
import re
import time
import xml.etree.ElementTree as ET

import httpx

FEEDS = [
    {"name": "BBC News", "url": "https://feeds.bbci.co.uk/news/rss.xml"},
    {"name": "The Hindu", "url": "https://www.thehindu.com/news/national/feeder/default.rss"},
    {"name": "The Indian Express", "url": "https://indianexpress.com/feed/"},
    {"name": "NDTV", "url": "https://feeds.feedburner.com/ndtvnews-latest"},
    {"name": "The Guardian", "url": "https://www.theguardian.com/world/rss"},
    {"name": "Al Jazeera", "url": "https://www.aljazeera.com/xml/rss/all.xml"},
]

CACHE_SECONDS = 600  # refresh at most every 10 minutes
RETRY_SECONDS = 60  # when every feed failed, try again after a minute
MAX_BYTES = 2_000_000
PER_FEED = 8

_TAG_RE = re.compile(r"<[^>]+>")
_cache = {"at": 0.0, "items": []}
_lock = asyncio.Lock()


def _clean(text):
    text = html.unescape(_TAG_RE.sub(" ", text or ""))
    return re.sub(r"\s+", " ", text).strip()


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def parse_feed(xml_text, source, limit=PER_FEED):
    """Turn RSS or Atom text into a list of headline dicts."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    items = []
    for node in root.iter():
        if _local(node.tag) not in ("item", "entry"):
            continue
        fields = {}
        for child in node:
            name = _local(child.tag)
            if name == "link":
                fields.setdefault("link", child.get("href") or (child.text or "").strip())
            elif name in ("title", "description", "summary", "pubDate", "published", "updated"):
                fields.setdefault(name, child.text or "")
        title = _clean(fields.get("title"))
        link = (fields.get("link") or "").strip()
        if not title or not link.startswith(("http://", "https://")):
            continue
        items.append({
            "source": source,
            "title": title,
            "link": link,
            "summary": _clean(fields.get("description") or fields.get("summary"))[:400],
            "published": (
                fields.get("pubDate") or fields.get("published") or fields.get("updated") or ""
            ).strip(),
        })
        if len(items) >= limit:
            break
    return items


def _interleave(groups):
    """Alternate between sources so no single paper fills the ticker."""
    out = []
    for i in range(max((len(g) for g in groups), default=0)):
        for g in groups:
            if i < len(g):
                out.append(g[i])
    return out


async def _fetch_one(client, feed):
    try:
        response = await client.get(feed["url"])
        response.raise_for_status()
        if len(response.content) > MAX_BYTES:
            return []
        return parse_feed(response.text, feed["name"])
    except Exception:  # noqa: BLE001 - a broken feed must never break the page
        return []


async def get_headlines():
    if time.time() - _cache["at"] < CACHE_SECONDS:
        return _cache["items"]
    async with _lock:
        if time.time() - _cache["at"] < CACHE_SECONDS:
            return _cache["items"]
        headers = {
            "User-Agent": "FakeNewsDetector/0.4 (+https://github.com/NetraHakhu/fake-news-mlops)"
        }
        async with httpx.AsyncClient(timeout=8, follow_redirects=True, headers=headers) as client:
            groups = await asyncio.gather(*[_fetch_one(client, f) for f in FEEDS])
        items = _interleave(groups)
        if items:
            _cache.update(at=time.time(), items=items)
        else:
            # keep any older items, and retry soon instead of on every request
            _cache["at"] = time.time() - CACHE_SECONDS + RETRY_SECONDS
        return _cache["items"]