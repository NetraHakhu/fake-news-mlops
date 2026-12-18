from fastapi.testclient import TestClient

from app.headlines import parse_feed
from app.main import app

RSS = """<?xml version="1.0"?>
<rss version="2.0"><channel><title>Demo</title>
<item>
  <title>First &amp; foremost</title>
  <link>https://example.com/a</link>
  <description>&lt;p&gt;Short summary&lt;/p&gt;</description>
  <pubDate>Thu, 17 Dec 2026 10:00:00 GMT</pubDate>
</item>
<item><title>Unsafe link</title><link>javascript:alert(1)</link></item>
</channel></rss>"""

ATOM = """<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry><title>Atom story</title><link href="https://example.com/b"/>
  <summary>Atom summary</summary><updated>2026-12-17T10:00:00Z</updated></entry>
</feed>"""


def test_parse_rss_items():
    items = parse_feed(RSS, "Demo")
    assert len(items) == 1
    assert items[0]["title"] == "First & foremost"
    assert items[0]["summary"] == "Short summary"
    assert items[0]["link"] == "https://example.com/a"


def test_parse_atom_items():
    items = parse_feed(ATOM, "Demo")
    assert items[0]["link"] == "https://example.com/b"
    assert items[0]["summary"] == "Atom summary"


def test_parse_garbage_returns_empty():
    assert parse_feed("not xml", "Demo") == []


def test_headlines_endpoint(monkeypatch):
    async def fake():
        return [{"source": "Demo", "title": "T", "link": "https://example.com",
                 "summary": "", "published": ""}]

    monkeypatch.setattr("app.main.get_headlines", fake)
    r = TestClient(app).get("/headlines")
    assert r.status_code == 200
    assert r.json()["sources"] == ["Demo"]