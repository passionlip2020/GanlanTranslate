"""Angular geometry, shared badge layout, and paginated reading without a headset."""

import numpy as np
import pytest

from vr_overlay import render, spatial_reading as reading
from vr_overlay.spatial_capture import CapturePlane
from vr_overlay.strings import STRINGS, translator


def rect(x, y, w, h):
    return np.array(((x, y), (x+w, y), (x+w, y+h), (x, y+h)))


def measure(quads, depth, previous=False, edge=16, glyph=16):
    transform = np.eye(4)
    transform[2, 3] = -depth
    plane = CapturePlane(transform, 1., 1.)
    n = len(quads)
    cards = reading.CardGeometry.from_cards(quads, (1000, 1000), np.full((n, 4), edge),
                                             np.full(n, 16), np.full(n, glyph))
    return reading.ReadingView.measure(cards, plane, np.eye(4), previous)


def test_texture_and_angular_thresholds_use_hysteresis():
    quad = rect(.49, .49, .02, .02)
    assert measure([quad], 1, edge=7).small[0]
    assert not measure([quad], 1, edge=8).small[0]
    assert measure([quad], 2.2).small[0]
    assert not measure([quad], 1.6).small[0]
    assert measure([quad], 1.6, previous=True).small[0]
    assert not measure([quad], 1.4, previous=True).small[0]
    assert measure([quad], 1, glyph=4).small[0]
    assert measure([quad], 1, previous=True, glyph=6).small[0]
    assert not measure([quad], 1, glyph=7).small[0]


def test_dense_badges_hit_nearest_original_and_stay_inside_texture():
    quads = [rect(.001 + i * .0002, .001, .0004, .0004) for i in range(12)]
    view = measure(quads, 1., edge=1)
    assert sorted(i for b in view.badges for i in b.members) == list(range(12))
    assert 1 < len(view.badges) < len(quads)
    for b in view.badges:
        assert b.rx <= b.x < 1000 - b.rx and b.ry <= b.y < 1000 - b.ry
    group = next(b for b in view.badges if len(b.members) > 1)
    uv = np.array((group.x, group.y)) / 1000
    winner = view.hit(uv)
    assert winner is not None and winner[0] == 1
    assert view.hit((.4, .4)) is None


def test_precise_nested_hits_win_over_expansion_and_ties_use_stable_index():
    big, tiny = rect(.4, .4, .2, .2), rect(.498, .498, .004, .004)
    view = measure([big, tiny, tiny], 1.)
    assert view.hit((.5, .5))[-1] == 1
    assert view.hit((.504, .5))[-1] == 0
    view = measure([tiny, tiny], 1.)
    assert view.hit((.504, .5))[-1] == 0
    assert view.hit((.504, .5), stable=1)[-1] == 1


def test_subpixel_card_is_marked_even_when_compositor_skips_text():
    blocks = [(rect(.499, .499, .002, .002), 's', 't')]
    size = render.spatial_texture_size(1., 1.)
    cards = render.spatial_card_geometry(blocks, False, size, 1.)
    plane = CapturePlane(np.eye(4), 1., 1.)
    head = np.eye(4)
    head[2, 3] = 1.
    view = reading.ReadingView.measure(cards, plane, head)
    args = (1., 1., [(blocks[0][0], 't')], 1., 1.)
    assert render.render_spatial_result(*args).getbbox() is None
    image = render.render_spatial_result(*args, hover_index=0, badges=view.badges)
    badge, = view.badges
    assert image.getpixel((badge.x, badge.y)) == render.hud.WHITE


def test_reading_order_spanning_titles_staggered_columns_and_unboxed_tail():
    boxes = [rect(.6, .3, .3, .1), rect(.1, .4, .3, .1), rect(.03, .02, .94, .1),
             rect(.6, .41, .3, .1), rect(.1, .29, .3, .1), rect(.02, .6, .96, .1),
             rect(.8, .8, .1, .1), rect(.1, .8, .1, .1), rect(.2, .001, .1, .1)]
    blocks = [(q, '', '') for q in boxes]
    assert reading.reading_order(blocks, 8) == (2, 4, 1, 0, 3, 5, 7, 6, 8)
    assert reading.reading_order(blocks, 0) == tuple(range(9))


def test_long_bilingual_pages_keep_every_line_and_headings_with_text():
    translation = [f'Line {i}' for i in range(47)]
    source = [f'Source {i}' for i in range(16)]
    blocks = [(rect(0., 0., 1., 1.), '\n'.join(source), '\n'.join(translation))]
    pages = render.layout_spatial_reader(blocks, show_original=True, ui_lang='en')
    assert len(pages) > 3
    assert [l.text for p in pages for l in p if not l.heading] == translation + source
    for p in pages:
        assert not p[-1].heading
        assert p[-1].y + render.line_height(p[-1].size) <= 710
    image = render.render_spatial_reader_page(pages, len(pages) - 1, 'en')
    assert image.size == (1280, 800) and image.mode == 'RGBA'


@pytest.mark.parametrize('lang', ['zh-CN', 'en', 'ja', 'ko'])
def test_tooltip_truncates_both_sections_and_localizes_hint(lang, monkeypatch):
    for key in ('readerTitle', 'readerPage', 'readerOpenHint', 'readerControls'):
        assert 'spatial.' + key in STRINGS[lang]
    labels = []
    monkeypatch.setattr(render, 'draw_text', lambda draw, xy, text, *args, **kwargs: labels.append(text))
    image = render.render_spatial_bilingual_tooltip('a\nb\nc\nd', 'A\nB\nC\nD', lang)
    assert image.width == 960 and image.height <= 480
    t = translator(lang)
    assert labels == [t('spatial.translated'), 'A', 'B', 'C…', t('spatial.original'),
                      'a', 'b', 'c…', t('spatial.readerOpenHint')]
