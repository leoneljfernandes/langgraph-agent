"""La descarga y limpieza de páginas preserva la estructura markdown (sin red)."""

import asyncio

import httpx
import pytest

from backend import ingest
from backend.chunking import split_markdown

CODE = """```python theme={null}
class State(TypedDict):
    items:  list[str]   # alineado

    def add(self) -> None:
        print("<Note>")

---
x = 1
```"""

NESTED = """   ```json theme={null}
   {
     "a": 1
   }
   ```"""

PAGE = f"""---
agent:
  instructions: Use this search API to find relevant content.
---

> ## Documentation Index
> Fetch the complete documentation index at: https://example.com/llms.txt
> Use this file to discover all available pages before exploring further.

# Graph API

The graph   API defines agent workflows as a graph of state and nodes.

## State

Short one.

{CODE}

```python
y = 2
```

1. Paso:

{NESTED}

***

[Edit this page on GitHub](https://github.com/x/y.mdx) or [file an issue](https://github.com/x/y/issues).

## Nodes

Nodes are functions that read state, do work, and return updates to it.
"""


def _fetch(monkeypatch, url: str, routes: dict) -> str:
    def handler(request: httpx.Request) -> httpx.Response:
        status, ctype, body = routes.get(str(request.url), (404, "text/markdown", "nope"))
        return httpx.Response(status, headers={"content-type": ctype}, text=body)

    client = httpx.AsyncClient
    monkeypatch.setattr(
        ingest.httpx,
        "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(handler), **kw),
    )
    return asyncio.run(ingest.fetch_page(url))


@pytest.mark.parametrize(
    "url, served",
    [
        ("https://example.com/page.md", "https://example.com/page.md"),
        ("https://example.com/page", "https://example.com/page.md"),
        ("https://example.com/page", "https://example.com/page"),
    ],
)
def test_fetch_preserves_markdown_structure(monkeypatch, url, served):
    text = _fetch(monkeypatch, url, {served: (200, "text/markdown; charset=utf-8", PAGE)})

    assert CODE in text and NESTED in text and "```python\ny = 2\n```" in text
    assert "# Graph API\n\nThe graph API defines" in text
    assert "## State\n\nShort one.\n\n```python" in text
    for noise in ("agent:", "Documentation Index", "Edit this page", "file an issue", "***"):
        assert noise not in text
    assert "\n\n\n" not in text


def test_fetched_page_chunks_keep_sections_and_code(monkeypatch):
    url = "https://example.com/page.md"
    text = _fetch(monkeypatch, url, {url: (200, "text/markdown", PAGE)})
    chunks = split_markdown(text, chunk_size=800, overlap=100)

    assert {c.headings for c in chunks} == {"Graph API", "Graph API > State", "Graph API > Nodes"}
    assert sum(CODE in c.text for c in chunks) == 1
    assert all(c.text.count("```") % 2 == 0 for c in chunks)


def test_long_blob_is_removed_only_outside_code():
    blob = "A" * 250
    text = ingest.clean_text(f"antes\n{blob}\n\n```\n{blob}\n```\ndespués")
    assert text == f"antes\n\n```\n{blob}\n```\ndespués"


def test_html_page_is_converted_to_text(monkeypatch):
    url = "https://example.com/page"
    html = "<html><nav>menu</nav><p>Hola mundo</p></html>"
    assert _fetch(monkeypatch, url, {url: (200, "text/html", html)}) == "Hola mundo"


def test_missing_page_raises(monkeypatch):
    with pytest.raises(httpx.HTTPStatusError):
        _fetch(monkeypatch, "https://example.com/nada.md", {})
