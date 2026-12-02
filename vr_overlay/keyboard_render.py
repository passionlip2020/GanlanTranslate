"""Texture layout, hit testing, and pointer art for the passive VR keyboard."""

from dataclasses import dataclass
from math import ceil

from PIL import Image, ImageDraw

from . import hud_art as hud, render
from .keyboard_ime import key_symbol
from .strings import translator

KB_W, KB_H = 1560, 680
KB_SIZE = (KB_W, KB_H)
LEFT, RIGHT = 16, KB_W - 16
UNIT = (RIGHT - LEFT) / 15.0
GAP = 10
PREVIEW_BOX = (270, 14, RIGHT - 500, 76)
HINT_BOX = (LEFT, 86, RIGHT - 204, 152)
HAND_COLORS = {'left': hud.SKY[:3], 'right': hud.AMBER[:3]}
TEXT = hud.WHITE
MUTED = hud.SLATE


@dataclass(frozen=True)
class Key:
    box: tuple
    label: str
    action: tuple | None
    active: bool = False
    size: int = 32
    sub_label: str = ''


@dataclass(frozen=True)
class KeyboardView:
    keys: dict[str, Key]
    draft: str
    composing: str
    placeholder: str
    status: str
    hint: str
    bg_alpha: float
    cursor_pos: int | None = None
    candidate_page: int = 0
    candidate_page_count: int = 0

    def key_at(self, uv):
        x, y = uv[0] * KB_W, uv[1] * KB_H
        if PREVIEW_BOX[0] <= x <= PREVIEW_BOX[2] and PREVIEW_BOX[1] <= y <= PREVIEW_BOX[3]:
            return 'preview'
        return next((name for name, key in self.keys.items()
                     if key.action and key.box[0] <= x <= key.box[2]
                     and key.box[1] <= y <= key.box[3]), None)


def paginate_candidates(
    candidates: tuple[str, ...], *, bar_left: int, bar_right: int,
    size: int = 26, min_width: int = 96, pad_x: int = 26, gap: int = 8,
    max_per_page: int = 9, y0: int = 86, y1: int = 152,
) -> list[list[tuple[int, str, tuple[int, int, int, int], int]]]:
    pages, page = [], []
    x = bar_left
    max_w = bar_right - bar_left
    for index, text in enumerate(candidates):
        label = f'{len(page) + 1} {text}'
        font_size = size
        width = max(min_width, ceil(render.text_width(label, size, True)) + pad_x)
        if page and (len(page) >= max_per_page or x + width > bar_right):
            pages.append(page)
            page = []
            x = bar_left
            label = f'1 {text}'
            width = max(min_width, ceil(render.text_width(label, size, True)) + pad_x)
        if width > max_w:
            width = max_w
            while ceil(render.text_width(label, font_size, True)) + pad_x > max_w and font_size > 18:
                font_size = max(18, font_size - 4)
        page.append((index, text, (x, y0, x + width, y1), font_size))
        x += width + gap
    if page:
        pages.append(page)
    return pages


def keyboard_view(ime, section, ui_lang, *, locked, poke_enabled, bg_alpha, notice=None,
                  cursor_pos=None, candidate_page=0, candidates=None):
    t = translator(ui_lang)
    keys = {}

    def add(name, box, label, action, active=False, size=32, sub_label=''):
        keys[name] = Key(box, label, action, active, size, sub_label)

    for index, mode in enumerate(('en', 'zh', 'ja')):
        x = LEFT + index * 85
        add('mode_' + mode, (x, 14, x + 75, 76), t('kb.' + mode),
            ('mode', mode), ime.mode == mode, 27)
    correction_enabled = ime.pinyin_correction
    add('correction', (RIGHT - 490, 14, RIGHT - 345, 76), t('kb.corr.on' if correction_enabled else 'kb.corr.off'),
        ('correction',), correction_enabled, 22)
    add('poke', (RIGHT - 335, 14, RIGHT - 190, 76), t('kb.poke.on' if poke_enabled else 'kb.poke.off'),
        ('poke',), poke_enabled, 22)
    add('lock', (RIGHT - 180, 14, RIGHT - 74, 76), t('kb.locked' if locked else 'kb.lock'),
        ('lock',), locked, 22)
    add('close', (RIGHT - 64, 14, RIGHT, 76), t('kb.close'), ('close',), size=36)

    hint = ''
    pages = []
    if ime.mode == 'en' or ime.symbol_page:
        hint = t('kb.hint.locked' if locked else 'kb.hint.resize')
    else:
        pages = paginate_candidates(ime.all_candidates if candidates is None else candidates,
                                    bar_left=16, bar_right=RIGHT - 110 if ime.mode == 'ja' else RIGHT)
        candidate_page = max(0, min(candidate_page, len(pages) - 1))
        if pages:
            for slot, (index, text, box, size) in enumerate(pages[candidate_page]):
                add(f'candidate_{slot}', box, f'{slot + 1} {text}',
                    ('candidate_global', index, text), size=size)
        if ime.mode == 'ja':
            add('kana', (RIGHT - 100, 86, RIGHT, 152), t('kb.kana.kata' if ime.ja_katakana else 'kb.kana.hira'),
                ('kana',), ime.ja_katakana, 26)

    def physical(name, y, u0, u1, label=None, *, action=None, active=False, size=32, sub_label=''):
        x0 = round(LEFT + u0 * UNIT + (GAP / 2 if u0 > 0 else 0))
        x1 = round(LEFT + u1 * UNIT - (GAP / 2 if u1 < 15 else 0))
        add(name, (x0, y, x1, y + 84), name.upper() if label is None else label,
            ('input', name) if action is None else action or None, active, size, sub_label)

    def characters(y, start, names, *, step=1.0):
        for index, name in enumerate(names):
            label = key_symbol(ime.mode, name) if ime.symbol_page else None
            physical(name, y, start + index * step, start + (index + 1) * step, label)

    def symbol(name, y, u0, u1):
        label = key_symbol(ime.mode, name, shifted=ime.shift)
        legend = '' if ime.shift else key_symbol('en', name, shifted=True)
        physical(name, y, u0, u1, label, sub_label=legend)

    physical('backspace', 174, 13, 15, '⌫')
    physical('clear', 268, 0, 1.5, t('kb.clear'), size=26)
    physical('enter', 362, 12.75, 15, 'Enter', size=30)
    physical('undo', 456, 12.25, 15, t('kb.undo'), size=26)
    if ime.symbol_page:
        characters(174, 0, '1234567890-=', step=13 / 12)
        characters(268, 1.5, '!@#$%^&*()「」', step=13.5 / 12)
        characters(362, 0, "_+/:;\"'~,.！…", step=12.75 / 12)
        characters(456, 0, '[]\\{}|<>?ー、。', step=12.25 / 12)
    else:
        for index, name in enumerate('\x601234567890-='):
            symbol(name, 174, index, index + 1)
        characters(268, 1.5, 'qwertyuiop')
        if ime.mode == 'en':
            symbol('[', 268, 11.5, 12.5)
            symbol(']', 268, 12.5, 13.5)
            symbol('\\', 268, 13.5, 15)
        else:
            physical('prev', 268, 11.5, 13.25, '‹', size=44,
                     action=('page', -1) if candidate_page > 0 else (),
                     sub_label=f'{candidate_page + 1}/{len(pages)}' if len(pages) > 1 else '')
            physical('next', 268, 13.25, 15, '›', size=44,
                     action=('page', 1) if candidate_page + 1 < len(pages) else ())
        physical('caps', 362, 0, 1.75, t('kb.caps'), action=('caps',), active=ime.caps, size=26)
        characters(362, 1.75, 'asdfghjkl')
        symbol(';', 362, 10.75, 11.75)
        symbol("'", 362, 11.75, 12.75)
        physical('shift', 456, 0, 2.25, '⇧', active=ime.shift)
        characters(456, 2.25, 'zxcvbnm')
        for index, name in enumerate(',.?'):
            symbol(name, 456, 9.25 + index, 10.25 + index)
    dictation = section.get('dictation_status')
    dictation_label = {'listening': '.stop', 'thinking': '.thinking'}.get(dictation, '')
    physical('cycle_mode', 550, 0, 1.5, t('kb.' + ime.mode), action=('cycle_mode',), size=28)
    physical('symbols', 550, 1.5, 2.75, t('kb.abc' if ime.symbol_page else 'kb.symbols'),
             action=('symbols',), active=ime.symbol_page, size=27)
    physical('cursor_left', 550, 2.75, 3.75, '◀', action=('cursor', -1))
    if ime.symbol_page:
        for i, name in enumerate('`？'):
            x = HINT_BOX[2] + GAP + 102 * i
            add(name, (x, 86, x + 92, 152), key_symbol(ime.mode, name), ('input', name))
    physical('space', 550, 3.75, 9.75, t('kb.space'))
    physical('cursor_right', 550, 9.75, 10.75, '▶', action=('cursor', 1))
    physical('dictation', 550, 10.75, 12.5, t('kb.dictation' + dictation_label),
             action=() if dictation == 'thinking' else ('dictation',),
             active=dictation == 'listening', size=19 if dictation == 'thinking' else 26)
    physical('confirm', 550, 12.5, 15, t('kb.send'), size=23 if ui_lang == 'en' else 30)
    status = section.get('confirm_status')
    if status == 'sending':
        status_label = t('kb.sending')
    elif section.get('pending_http'):
        status_label = t('kb.loading')
    elif notice:
        status_label = t(notice)
    elif status and status.endswith('_failed'):
        status_label = t('kb.failed')
    else:
        status_label = ''
    placeholder = t('kb.placeholder')
    if dictation == 'listening':
        placeholder = section.get('dictation_preview') or t('dictation.listeningHint')
    return KeyboardView(keys, section.get('pending') or '', ime.composing_display,
                        placeholder, status_label, hint, bg_alpha, cursor_pos, candidate_page, len(pages))


def _center(draw, box, label, size, ink, **kwargs):
    x0, y0, x1, y1 = box
    label = render.fit(label, size, x1 - x0 - 14, True)
    render.draw_text(draw, ((x0 + x1 - render.text_width(label, size, True)) / 2,
                            (y0 + y1 - render.line_height(size)) / 2), label, size, ink, True, **kwargs)


PREVIEW_FONT_SIZE = 28


def preview_layout(view) -> dict:
    left, right = PREVIEW_BOX[0] + 15, PREVIEW_BOX[2] - 15
    status = render.fit(view.status, 19, 142, True) if view.status else ''
    if status:
        right -= render.text_width(status, 19, True) + 14
    draft = view.draft.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
    cursor = len(draft) if view.cursor_pos is None else max(0, min(len(draft), view.cursor_pos))
    size = PREVIEW_FONT_SIZE
    widths = [render.text_width(char, size) for char in draft]
    ellipsis = render.text_width('…', size)
    composing_size = size
    compose_limit = right - left - 2 * ellipsis - 8
    compose_width = render.text_width(view.composing, composing_size)
    while compose_width > compose_limit and composing_size > 18:
        composing_size -= 2
        compose_width = render.text_width(view.composing, composing_size)
    compose_width = min(compose_width, compose_limit)

    start = end = cursor
    before = after = 0.0
    # Leave room for clipping marks and give each side of the caret context.
    budget = right - left - compose_width - 4
    while True:
        can_left = start > 0 and (before + widths[start - 1] + after
                                 + ellipsis * ((start > 1) + (end < len(draft))) <= budget)
        can_right = end < len(draft) and (before + after + widths[end]
                                          + ellipsis * ((start > 0) + (end + 1 < len(draft))) <= budget)
        if can_left and (not can_right or before <= after):
            start -= 1
            before += widths[start]
        elif can_right:
            after += widths[end]
            end += 1
        else:
            break

    x = left + (ellipsis if start else 0)
    caret_x = x + before
    char_xs = [x]
    for index in range(start, end):
        char_xs.append(char_xs[-1] + widths[index])
    for index in range(cursor - start + 1, len(char_xs)):
        char_xs[index] += compose_width
    return {'draft': draft, 'cursor_pos': cursor, 'vis_start': start, 'vis_end': end,
            'char_xs': tuple(char_xs), 'caret_x': caret_x, 'compose_width': compose_width,
            'compose_size': composing_size, 'scroll_x': sum(widths[:start]), 'left': left,
            'right': right, 'status': status}


def preview_cursor_at_x(view, px_x: float) -> int:
    layout = preview_layout(view)
    start, end = layout['vis_start'], layout['vis_end']
    cursor, compose_width = layout['cursor_pos'], layout['compose_width']
    xs = layout['char_xs']
    for offset, (left, right) in enumerate(zip(xs, xs[1:])):
        index = start + offset
        if index == cursor:
            left += compose_width
        if px_x < (left + right) / 2:
            return index
    return end


def _draw_full_label(draw, x, y, label, size, width, ink, *, bold=False, **stroke):
    measured = render.text_width(label, size, bold)
    if measured <= width:
        render.draw_text(draw, (x, y), label, size, ink, bold, **stroke)
        return
    # An unusually long candidate or composition can exceed the box even at 18px.
    # Preserve the complete label by compressing it horizontally in that case.
    layer = Image.new('RGBA', (ceil(measured) + 8, render.line_height(size) + 4))
    render.draw_text(ImageDraw.Draw(layer), (4, 2), label, size, ink, bold, **stroke)
    layer = layer.resize((max(1, int(width)), layer.height), Image.Resampling.LANCZOS)
    draw.bitmap((round(x), round(y) - 2), layer.getchannel('A'), fill=ink)


def _preview(draw, view, stroke):
    x0, y0, x1, y1 = PREVIEW_BOX
    layout = preview_layout(view)
    size = PREVIEW_FONT_SIZE
    y = (y0 + y1 - render.line_height(size)) / 2
    status = layout['status']
    if status:
        render.draw_text(draw, (x1 - 15 - render.text_width(status, 19, True),
                                (y0 + y1 - render.line_height(19)) / 2),
                         status, 19, hud.AMBER, True, **stroke)
    if not (view.draft or view.composing):
        label = render.fit(view.placeholder, size, layout['right'] - layout['left'])
        render.draw_text(draw, (layout['left'], y), label, size, MUTED, **stroke)
        return

    start, end = layout['vis_start'], layout['vis_end']
    cursor, xs, caret_x = layout['cursor_pos'], layout['char_xs'], layout['caret_x']
    compose_width = layout['compose_width']
    if start:
        render.draw_text(draw, (layout['left'], y), '…', size, MUTED, **stroke)
    for index in range(start, end):
        x = xs[index - start] + (compose_width if index == cursor else 0)
        render.draw_text(draw, (x, y), layout['draft'][index], size, TEXT, **stroke)
    if end < len(view.draft):
        x = xs[-1] + (compose_width if cursor == end else 0)
        render.draw_text(draw, (x, y), '…', size, MUTED, **stroke)
    if view.composing:
        compose_size = layout['compose_size']
        _draw_full_label(draw, caret_x, (y0 + y1 - render.line_height(compose_size)) / 2,
                         view.composing, compose_size, compose_width, hud.SKY, **stroke)
        draw.line((caret_x, y1 - 13, caret_x + compose_width, y1 - 13),
                  fill=hud.SKY, width=2)
    draw.line((caret_x, y0 + 13, caret_x, y1 - 12), fill=hud.AMBER, width=3)


def _key_label(draw, name, key, ink, stroke):
    if key.sub_label:
        x = key.box[2] - 9 - render.text_width(key.sub_label, 17, True)
        _draw_full_label(draw, x, key.box[1] + 6, key.sub_label, 17,
                         key.box[2] - x - 8, MUTED, bold=True, **stroke)
    if name.startswith('candidate_'):
        x0, y0, x1, y1 = key.box
        width = min(x1 - x0 - 14, render.text_width(key.label, key.size, True))
        _draw_full_label(draw, (x0 + x1 - width) / 2,
                         (y0 + y1 - render.line_height(key.size)) / 2,
                         key.label, key.size, width, ink, bold=True, **stroke)
        return
    if name not in ('backspace', 'shift'):
        _center(draw, key.box, key.label, key.size, ink, **stroke)
        return
    x0, y0, x1, y1 = key.box
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    if name == 'backspace':
        paths = (((-21, 0), (-9, -13), (18, -13), (18, 13), (-9, 13), (-21, 0)),
                 ((-3, -6), (9, 6)), ((-3, 6), (9, -6)))
    else:
        paths = (((0, -16), (16, 0), (8, 0), (8, 13), (-8, 13), (-8, 0), (-16, 0), (0, -16)),)
    for path in paths:
        points = [(x + dx, y + dy) for dx, dy in path]
        if stroke:
            draw.line(points, fill=stroke['stroke_fill'], width=7, joint='curve')
        draw.line(points, fill=ink, width=3, joint='curve')


def render_keyboard(view, hover=(), pressed=()):
    """Draw each hand's highlights from (side, key name) pairs."""
    alpha = view.bg_alpha
    image = Image.new('RGBA', KB_SIZE)
    draw = ImageDraw.Draw(image)
    stroke = {'stroke_width': 2, 'stroke_fill': hud.STROKE} if alpha < 0.55 else {}
    if alpha:
        render._plate(draw, (0, 0, KB_W - 1, KB_H - 1), 20, (*hud.SHELL[:3], round(255 * alpha)), (*hud.EDGE[:3], round(255 * alpha)))
        render._plate(draw, PREVIEW_BOX, 13, (*hud.CARD[:3], round(255 * alpha)),
                       (*hud.EDGE[:3], round(255 * alpha)), 2)
    _preview(draw, view, stroke)
    if view.hint:
        _center(draw, HINT_BOX, view.hint, 22, MUTED, **stroke)
    for name, key in view.keys.items():
        hands = [side for side in HAND_COLORS if (side, name) in hover or (side, name) in pressed]
        held = any((side, name) in pressed for side in hands)
        confirm = name == 'confirm'
        opacity = 1 if confirm or held else max(0.85, alpha) if hands else alpha
        fill = hud.SELECTED if confirm or held or key.active else hud.CONTROL
        outline = hud.MINT if confirm else hud.REVERSE if key.active else hud.EDGE
        if opacity:
            a = round(255 * opacity)
            render._plate(draw, key.box, 13, (*fill[:3], a), (*outline[:3], a), 2)
        x0, y0, x1, y1 = key.box
        for index, side in enumerate(hands):
            left = x0 + 10 + index * ((x1 - x0) // 2)
            right = (x0 + x1) // 2 - 3 if len(hands) == 2 and index == 0 else x1 - 10
            draw.line((left, y1 - 5, right, y1 - 5), fill=HAND_COLORS[side],
                      width=5 if (side, name) in pressed else 3)
        ink = outline if confirm or key.active else TEXT if key.action else MUTED
        _key_label(draw, name, key, ink, stroke if opacity < 0.55 else {})
    return image


def cursor_image(side, *, poke=False, hover=False, pressed=False):
    image = Image.new('RGBA', (40, 40))
    draw = ImageDraw.Draw(image)
    color = HAND_COLORS[side]
    brightness = 0.45 if pressed else 0.20 if hover else 0.0
    tint = tuple(round(value + (255 - value) * brightness) for value in color)
    if poke:
        draw.ellipse((3, 3, 36, 36), outline=hud.STROKE, width=7)
        draw.ellipse((5, 5, 34, 34), outline=tint, width=5 if pressed else 3)
    else:
        draw.ellipse((6, 6, 33, 33), fill=hud.SHELL, outline=tint, width=3)
    radius = 5 if pressed else 3
    draw.ellipse((20 - radius, 20 - radius, 19 + radius, 19 + radius), fill=tint)
    return image
