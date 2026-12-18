from docpipe.parse import detect_repeat_token, has_repeat, parse_page, split_blocks, strip_think, tag_strip
from conftest import LOOP_HTML, PAGE_HTML


def test_blocks_types_boxes_and_language():
    blocks, info = parse_page(PAGE_HTML, 3, 612, 792, complete=True)
    assert [b.type for b in blocks] == ["page_header", "title", "section_header", "text", "table", "page_footer"]
    assert [b.order for b in blocks] == list(range(6)) and blocks[0].id == "p3-b0"
    t = blocks[1]
    assert t.bbox == [61.2, 79.2, 550.8, 118.8] and t.bbox_norm == [0.1, 0.1, 0.9, 0.15]
    text = blocks[3]
    assert text.language == "bn" and "12,345.67" in text.text and text.quality == "exact"
    tab = blocks[4]
    assert tab.html and "<table>" in tab.html and "Rice | ১২" in tab.text
    assert blocks[1].language == "en" and not info["blank"]


def test_unfinished_output_keeps_closed_blocks_only():
    blocks, info = parse_page(LOOP_HTML, 1, 612, 792, complete=False)
    assert len(blocks) == 1 and blocks[0].text == "First paragraph is fine."
    assert blocks[0].quality == "repaired" and info["dropped_open"] == 1


def test_block_level_loop_dropped():
    one = '<div data-bbox="0 0 10 10" data-label="Text"><p>Same line</p></div>'
    blocks, info = parse_page(one * 5, 1, 100, 100, complete=False)
    assert len(blocks) == 1 and info["dropped_dupes"] == 4


def test_blank_page_and_bare_html():
    blocks, info = parse_page('<div data-bbox="0 0 1000 1000" data-label="Blank-Page"></div>', 1, 10, 10, complete=True)
    assert blocks == [] and info["blank"]
    blocks, info = parse_page("<p>No layout here</p>", 1, 10, 10, complete=True)
    assert info["no_layout"] and blocks[0].text == "No layout here" and "no_layout" in blocks[0].flags


def test_split_blocks_nested_divs():
    html = ('<div data-label="Text" data-bbox="1 2 3 4"><div>inner</div><p>x</p></div>'
            '<div data-label="Text" data-bbox="5 6 7 8"><p>cut off by the token ca')
    rb = split_blocks(html)
    assert len(rb) == 2 and rb[0].complete and not rb[1].complete and rb[0].bbox == [1, 2, 3, 4]


def test_official_repeat_check():
    assert not has_repeat(PAGE_HTML)
    assert has_repeat(LOOP_HTML)
    assert detect_repeat_token("ab" * 20)
    assert not detect_repeat_token("the cat sat on the mat")


def test_tag_strip_cuts_loop_tail():
    b = tag_strip(LOOP_HTML, 2)
    assert b.quality == "degraded" and b.type == "text" and "tag_strip" in b.flags
    assert b.text.startswith("First paragraph is fine.") and len(b.text) < 120


def test_strip_think_echo():
    assert strip_think("<think>\n\n</think>\n\nhello") == "hello"
    assert strip_think("<think>reasoning</think> hi") == "hi"


def test_language_tags():
    from docpipe.lang import tag
    assert tag("আমার সোনার বাংলা") == "bn"
    assert tag("Invoice number and total") == "en"
    assert tag("মোট পরিমাণ Total amount") == "bn+en"
    assert tag("12,345") == "und"
