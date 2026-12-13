"""A blank sheet goes into the order, and comes out as an ordinary page.

    "I want to use the arranger to be able to move it and add a blank page
     inside directly... it can be read as plain text in the same format."
    -- 2026-12-13

Three things have to hold for that to be true, and each one is a case here.

* The sheet lands **where a paste would land** -- after the selection, or
  after the focused page -- and in **the size of the page beside it**. His
  notebooks are PDF-backed and odd-sized (187.8 x 391.4), so an A4 default
  would be a visible seam; A4 is only what an empty order gets.
* The window's command does it: the toolbar button exists, Ctrl+B reaches
  `insert_blank` through the same keysym dispatch Ctrl+D uses, and one
  insert is one undo step.
* The written file has the blank page as **the format's own plain text** --
  `<page>` with a solid `<background>` and an empty `<layer>` -- and reading
  the file back gives a page of that size with no strokes.

No notebook of his is needed: the test writes its own two-page `.xopp`.

Run from the project root:

    python tests/test_the_arranger_inserts_a_blank_page.py
"""
from __future__ import annotations

import gzip
import sys
import tempfile
import types
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xp.workers.arranger import writer
from xp.workers.arranger.arrangement import Arrangement
from xp.workers.arranger.blank import A4
from xp.workers.arranger.xopp import Notebook

BOX = (187.8236, 391.3654)        # one of his: a Q base page

HEAD = ('<?xml version="1.0" standalone="no"?>\n'
        '<xournal creator="xournalpp 1.3.3+dev" fileversion="4">\n'
        '<title>Xournal++ document</title>')

PAGE = ('<page width="{w}" height="{h}">\n'
        '<background type="solid" color="#ffffffff" style="plain"/>\n'
        '<layer>\n'
        '<stroke tool="pen" color="#000000ff" width="0.5">'
        '10 10 20 20 30 10</stroke>\n'
        '</layer>\n'
        '</page>')


def a_notebook(path: Path, pages: int = 2) -> Path:
    body = '\n'.join(PAGE.format(w=BOX[0], h=BOX[1]) for _ in range(pages))
    with gzip.open(path, 'wb') as out:
        out.write((HEAD + '\n' + body + '\n</xournal>\n').encode('utf-8'))
    return path


class ABlankSheetInTheOrder(unittest.TestCase):

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix='xp-blank-')
        self.root = Path(self.folder.name)
        self.path = a_notebook(self.root / 'notes.xopp', 3)
        self.side = Notebook(self.path)
        self.order = Arrangement()
        self.source = self.order.add_source(self.side, self.path, 'notes')

    def tearDown(self):
        self.order.close()
        self.folder.cleanup()

    def labels(self):
        return [label for label, _index in self.order.order()]

    def test_it_lands_after_the_selection_at_that_pages_size(self):
        self.order.select_only(self.order[0].uid)
        made = self.order.blank_page(*self.source.page_box(0))
        self.assertEqual(self.labels(), ['notes', 'blank', 'notes', 'notes'])
        self.assertEqual(self.order.selection, set(made))
        self.assertEqual(self.order.blank_source.side.page_box(0), BOX)

    def test_one_insert_is_one_undo_step(self):
        self.order.blank_page(*BOX)
        self.assertEqual(len(self.order), 4)
        self.assertTrue(self.order.undo())
        self.assertEqual(self.labels(), ['notes', 'notes', 'notes'])
        self.assertTrue(self.order.redo())
        self.assertEqual(len(self.order), 4)

    def test_blank_sheets_share_one_document(self):
        self.order.blank_page(*BOX)
        self.order.blank_page(*BOX)
        self.assertEqual(len(self.order.sources), 2)
        self.assertEqual(self.labels().count('blank'), 2)

    def test_an_empty_order_gets_a4(self):
        empty = Arrangement()
        empty.blank_page()
        self.assertEqual(empty.blank_source.side.page_box(0), A4)

    def test_the_written_page_is_the_formats_own_plain_text(self):
        self.order.select_only(self.order[0].uid)
        self.order.blank_page(*BOX)
        target = self.root / 'arranged.xopp'
        made = writer.build(self.order, target)
        self.assertEqual(made.pages, 4)

        ET.fromstring(gzip.open(target, 'rb').read())     # valid as a whole
        back = Notebook(target)
        try:
            self.assertEqual(back.pages, 4)
            page = back.page_xml(1).decode('utf-8')
            self.assertIn('type="solid"', page)
            self.assertIn('<layer/>', page)
            self.assertEqual(back.page_box(1), BOX)
            self.assertEqual(back.stroke_count(1), 0)
        finally:
            back.close()

    def test_a_blank_page_can_be_the_first_page_of_the_file(self):
        """It carries a header, so nothing else has to be in front of it."""
        only = Arrangement()
        only.blank_page(*BOX)
        target = self.root / 'only-blank.xopp'
        writer.build(only, target)
        ET.fromstring(gzip.open(target, 'rb').read())
        back = Notebook(target)
        try:
            self.assertEqual(back.pages, 1)
            self.assertEqual(back.page_box(0), BOX)
        finally:
            back.close()


class TheWindowsBlankPageCommand(unittest.TestCase):
    """The real window, withdrawn: the button, the key, and the gap."""

    @classmethod
    def setUpClass(cls):
        try:
            import tkinter as tk
            tk.Tk().destroy()
        except Exception as exc:                       # no display, no window
            raise unittest.SkipTest(f'no Tk: {exc}')

    def setUp(self):
        from xp.workers.arranger.arrangergui import ArrangerApp

        self.folder = tempfile.TemporaryDirectory(prefix='xp-blank-gui-')
        self.path = a_notebook(Path(self.folder.name) / 'notes.xopp', 4)
        self.side = Notebook(self.path)
        self.order = Arrangement()
        self.source = self.order.add_source(self.side, self.path, 'notes')
        self.app = ArrangerApp(self.order)
        self.app.root.withdraw()

    def tearDown(self):
        try:
            self.app.root.destroy()
        except Exception:
            pass
        self.order.close()
        self.folder.cleanup()

    def texts(self, widget=None):
        widget = self.app.root if widget is None else widget
        found = []
        for child in widget.winfo_children():
            try:
                found.append(str(child.cget('text')))
            except Exception:
                pass
            found.extend(self.texts(child))
        return found

    def labels(self):
        return [label for label, _index in self.order.order()]

    def test_the_toolbar_offers_it(self):
        self.assertIn('Blank page', self.texts())

    def test_the_key_table_advertises_it(self):
        from xp.workers.arranger.arrangergui import (ARRANGE_HOTKEYS,
                                                     ARRANGE_PLAIN_KEYS)
        rows = [row for _title, group in ARRANGE_HOTKEYS for row in group]
        self.assertIn(('Insert a blank page', 'Ctrl+B', None), rows)
        self.assertIn('Ctrl+B', ARRANGE_PLAIN_KEYS)

    def test_ctrl_b_inserts_after_the_focused_page(self):
        from xp.workers.arranger.arrangergui import CTRL

        self.app._set_focus(self.order[1].uid)
        self.order.clear_selection()
        event = types.SimpleNamespace(keysym='b', state=CTRL)
        self.assertEqual(self.app._on_any_key(event), 'break')
        self.assertEqual(self.labels(),
                         ['notes', 'notes', 'blank', 'notes', 'notes'])

    def test_the_sheet_takes_the_neighbouring_pages_size(self):
        self.app._set_focus(self.order[1].uid)
        self.app.insert_blank()
        self.assertEqual(self.order.blank_source.side.page_box(0),
                         self.source.page_box(1))

    def test_it_draws_as_a_card_like_any_page(self):
        from xp.workers.arranger.arrangergui import ArrangerApp

        self.app.insert_blank()
        kind, image = ArrangerApp._render_one(self.order.blank_source, 0, 136)
        self.assertEqual(kind, 'image')
        # A tall page is fitted by its height, so the picture is inside the
        # card's box rather than exactly its width.
        self.assertLessEqual(image.size[0], 136)
        self.assertGreater(image.size[0], 1)

    def test_a_second_one_goes_after_the_first(self):
        self.app.insert_blank()
        self.app.insert_blank()
        self.assertEqual(self.labels()[-2:], ['blank', 'blank'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
