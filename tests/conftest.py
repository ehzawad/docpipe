import asyncio
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from docpipe.chandra import BackendError, Completion  # noqa: E402

FIX = os.path.join(os.path.dirname(__file__), "fixtures")

# A Chandra OCR 2 style page (layout divs, boxes 0-1000), as the model writes it.
PAGE_HTML = (
    '<div data-bbox="100 40 900 80" data-label="Page-Header"><p>Annual Report 2026</p></div>'
    '<div data-bbox="100 100 900 150" data-label="Title"><h1>Docpipe Test Page</h1></div>'
    '<div data-bbox="100 160 900 190" data-label="Section-Header"><h2>1. Introduction</h2></div>'
    '<div data-bbox="100 200 900 300" data-label="Text"><p>আমার সোনার বাংলা, আমি তোমায় ভালোবাসি। Total: 12,345.67 টাকা</p></div>'
    '<div data-bbox="100 320 900 500" data-label="Table"><table><tr><th>Item</th><th>Qty</th></tr>'
    '<tr><td>Rice</td><td>১২</td></tr><tr><td>Oil</td><td>3</td></tr></table></div>'
    '<div data-bbox="400 950 600 980" data-label="Page-Footer"><p>Page 1</p></div>'
)
LOOP_HTML = ('<div data-bbox="100 100 900 150" data-label="Text"><p>First paragraph is fine.</p></div>'
             '<div data-bbox="100 160 900 900" data-label="Table"><table><tr><td>'
             + "0 0 0 0 " * 400)


class FakeBackend:
    """scripted vLLM stand-in: each item is a Completion, an exception, or a callable(kwargs) -> Completion"""

    def __init__(self, script=None, default=None, delay=0.0):
        self.script = list(script or [])
        self.default = default or Completion(PAGE_HTML, "stop", 200)
        self.calls = []
        self.delay = delay

    async def complete(self, png_b64, **kw):
        self.calls.append(kw)
        if self.delay:
            await asyncio.sleep(self.delay)
        item = self.script.pop(0) if self.script else self.default
        if callable(item) and not isinstance(item, Completion):
            item = item(kw)
        if isinstance(item, Exception):
            raise item
        return item

    async def ready(self):
        return True

    async def close(self):
        pass


@pytest.fixture
def fake_backend():
    return FakeBackend()


__all__ = ["FakeBackend", "PAGE_HTML", "LOOP_HTML", "FIX", "BackendError", "Completion"]
