"""A blank page, as a document the arranger already knows how to handle.

    "I want to use the arranger to add a blank page inside directly."

A blank page is not a new kind of thing in the arranger. It is one more
`side`: the same five methods `xopp.Notebook` has (`pages`, `page_xml`,
`page_element`, `page_box`, `render`, `stroke_count`), and `kind = 'xopp'`,
so every part of the program that already works on a page works on this one
-- the grid draws it with `thumb.render_page`, the preview parses it with
`PageArt`, and `writer.build` copies its bytes out like any other page
instead of growing a branch for "and if the page is blank".

**The page is plain text in the file's own format.** His reason, 2026-12-13:
everything he keeps comes back in the same form, so a blank page must be
`<page>` with a solid `<background>` and an empty `<layer>`, written as the
same gzipped XML as every other page. There is no XP-only marker on it: open
the result in Xournal++ and the blank page is a page you can draw on, and
reading it back gives a page indistinguishable from one Xournal++ made.

**Its size is the page it was inserted beside, not A4.** His notebooks are
PDF-backed and odd-sized (187.8 x 391.4 is one of his); an A4 sheet dropped
into the middle of those is a visible seam. So the window asks the
neighbouring page for its box and mints a blank of that size -- which is
why one source holds many pages of different sizes rather than one fixed
page repeated.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import List, Tuple

# The fallbacks `xopp.Notebook.page_box` and `thumb.render_page` already use,
# repeated by value for the same reason the palette is: this package opens
# with nothing of XP's imported.
A4 = (595.275591, 841.889764)

LABEL = 'blank'

# Xournal++ writes a header per document; a blank page can be the *first*
# page of an arrangement, in which case `writer._header` takes this one.
HEADER = (b"<?xml version='1.0' encoding='UTF-8'?>\n"
          b'<xournal creator="XP arranger" fileversion="4">\n'
          b'<title>Xournal++ document - see https://xournalpp.github.io/</title>')


def page_xml(width: float, height: float,
             colour: str = '#ffffffff', style: str = 'plain') -> bytes:
    """One blank `<page>`, as the bytes that go into the file.

    `colour` and `style` are the two attributes Xournal++ reads on a solid
    background; the defaults are the white plain sheet it makes for a new
    page. The layer is empty and present -- Xournal++ draws into the last
    layer of a page, and a page with none is a page it has to repair.
    """
    return (
        f'<page width="{width:.6f}" height="{height:.6f}">\n'
        f'<background type="solid" color="{colour}" style="{style}"/>\n'
        '<layer/>\n'
        '</page>'
    ).encode('utf-8')


class Blank:
    """A growing document of blank pages, one per size asked for.

    `add(width, height)` mints a page and returns its index; the arrangement
    then references that index like any other page. Nothing is on disk, so
    `path` is None and the window's "beside the source document" lookups
    (the PDF background search) skip it on their own.
    """

    kind = 'xopp'
    header = HEADER

    def __init__(self):
        self._boxes: List[Tuple[float, float]] = []

    def add(self, width: float = None, height: float = None) -> int:
        """Record one more blank page of this size; give back its index."""
        if width is None or height is None:
            width, height = A4
        width = float(width) if float(width) > 0 else A4[0]
        height = float(height) if float(height) > 0 else A4[1]
        self._boxes.append((width, height))
        return len(self._boxes) - 1

    # ---------------- the side's interface ----------------

    @property
    def pages(self) -> int:
        return len(self._boxes)

    def page_box(self, index: int) -> Tuple[float, float]:
        return self._boxes[index]

    def page_xml(self, index: int) -> bytes:
        width, height = self._boxes[index]
        return page_xml(width, height)

    def page_element(self, index: int) -> ET.Element:
        return ET.fromstring(self.page_xml(index))

    def stroke_count(self, index: int) -> int:
        return 0

    def strokes(self, index: int):
        return []

    def render(self, index: int, scale: float):
        from .thumb import render_page
        return render_page(self.page_element(index), scale)

    def close(self) -> None:
        pass

    def __repr__(self):
        return f'<Blank {self.pages} page(s)>'
