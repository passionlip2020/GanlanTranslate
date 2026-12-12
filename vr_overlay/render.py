"""Pillow rendering for the passive VR overlay surfaces."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vr_overlay import hud_art as hud
from vr_overlay import spatial_reading
from vr_overlay.settings import DEFAULTS, LIMITS, MOUNTS
from vr_overlay.strings import normalize, translator


def render_cursor_dot(highlight=True):
    return hud.cursor(highlight)


# ---- 主程序的颜色令牌 ----
BG = (233, 240, 234, 255)          # panel --bg #E9F0EA
SURFACE = (255, 255, 255, 255)
SURFACE_SOFT = (245, 248, 244, 255)
GREEN_50 = (228, 242, 232, 255)
GREEN_100 = (207, 230, 215, 255)
GREEN_400 = (95, 192, 141, 255)
GREEN_600 = (31, 122, 77, 255)
GREEN_700 = (23, 100, 62, 255)
PRIMARY = (30, 86, 61, 255)
INK = (18, 38, 26, 255)
INK_2 = (63, 91, 73, 255)
INK_3 = (124, 146, 133, 255)
INK_4 = (154, 175, 161, 255)
LINE = (227, 234, 225, 255)
LINE_STRONG = (203, 217, 199, 255)
WARN = (180, 83, 9, 255)
DANGER = (196, 70, 58, 255)
DANGER_BG = (252, 237, 235, 255)

LANGUAGES = [('zh-CN', '简体中文'), ('zh-TW', '繁體中文'), ('en', 'English'), ('ja', '日本語'),
             ('ko', '한국어'), ('ru', 'Русский'), ('es', 'Español'), ('fr', 'Français'),
             ('de', 'Deutsch'), ('pt', 'Português'), ('it', 'Italiano'), ('id', 'Indonesia')]
UI_LANGUAGE_NAMES = {'zh-CN': '中文', 'en': 'English', 'ja': '日本語', 'ko': '한국어'}

FONT_DIR = os.path.join(os.environ.get('WINDIR', r'C:\Windows'), 'Fonts')
# ---------------- 字体与排版 ----------------

@lru_cache(maxsize=64)
def _font(kind: str, size: int):
    names = {
        'cjk': ['msyh.ttc', 'msyh.ttf', 'simhei.ttf'],
        'cjk_bold': ['msyhbd.ttc', 'msyh.ttc'],
        'latin': ['segoeui.ttf', 'msyh.ttc'],
        'latin_bold': ['segoeuib.ttf', 'msyhbd.ttc'],
        'hangul': ['malgun.ttf', 'msyh.ttc'],
        'hangul_bold': ['malgunbd.ttf', 'malgun.ttf'],
    }[kind]
    for name in names:
        path = os.path.join(FONT_DIR, name)
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size, index=0) if path.endswith('.ttc') else ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _is_hangul(ch: str) -> bool:
    code = ord(ch)
    return 0xAC00 <= code <= 0xD7A3 or 0x1100 <= code <= 0x11FF or 0x3130 <= code <= 0x318F


def _font_for(ch: str, size: int, bold: bool):
    # YaHei maps typographic apostrophes to a full CJK cell, splitting contractions.
    if ch in '‘’':
        return _font('latin_bold' if bold else 'latin', size)
    if _is_hangul(ch):
        return _font('hangul_bold' if bold else 'hangul', size)
    return _font('cjk_bold' if bold else 'cjk', size)


def _runs(text: str, size: int, bold: bool):
    """按字体切段：韩文用 Malgun，其他用微软雅黑。"""
    runs = []
    for ch in text:
        font = _font_for(ch, size, bold)
        if runs and runs[-1][1] is font:
            runs[-1][0] += ch
        else:
            runs.append([ch, font])
    return runs


@lru_cache(maxsize=8192)
def _char_width(ch: str, size: int, bold: bool) -> float:
    return _font_for(ch, size, bold).getlength(ch)


def _px(size: int) -> int:
    return max(8, int(round(size)))


def text_width(text: str, size: int, bold: bool = False) -> float:
    px = _px(size)
    return sum(_char_width(ch, px, bold) for ch in text)


def draw_text(draw: ImageDraw.ImageDraw, xy, text: str, size: int, fill, bold: bool = False,
              stroke_width: int = 0, stroke_fill=None):
    x, y = xy
    px = _px(size)
    for chunk, font in _runs(text, px, bold):
        draw.text((x, y), chunk, font=font, fill=fill, stroke_width=stroke_width, stroke_fill=stroke_fill)
        x += font.getlength(chunk)
    return x


def _tokens(text: str):
    """拆成可换行的片段：中日文每个字一段，拉丁单词、韩文词（韩文按空格换行）连同后面的空格一段。"""
    token = ''
    for ch in text:
        if ch == '\n':
            if token:
                yield token
                token = ''
            yield '\n'
        elif ord(ch) > 0x2E80 and not _is_hangul(ch):   # 中日
            if token:
                yield token
                token = ''
            yield ch
        elif ch == ' ':
            yield token + ' '
            token = ''
        else:
            token += ch
    if token:
        yield token


def wrap(text: str, size: int, max_width: float, bold: bool = False, max_lines: int = 0):
    lines, line, width = [], '', 0.0
    for token in _tokens(text or ''):
        if token == '\n':
            lines.append(line)
            line, width = '', 0.0
            continue
        w = text_width(token, size, bold)
        if line and width + w > max_width:
            lines.append(line.rstrip())
            line, width = '', 0.0
            token = token.lstrip()
            w = text_width(token, size, bold)
        if w > max_width and len(token) > 1:   # 超长单词硬切
            start, w = 0, 0
            for i, ch in enumerate(token):
                advance = _char_width(ch, _px(size), bold)
                if i > start and w + advance > max_width:
                    lines.append(token[start:i])
                    start, w = i, 0
                w += advance
            token = token[start:]
        line += token
        width += w
    if line or not lines:
        lines.append(line.rstrip())
    if max_lines and len(lines) > max_lines:
        lines = lines[:max_lines]
        last = lines[-1]
        while last and text_width(last + '…', size, bold) > max_width:
            last = last[:-1]
        lines[-1] = last + '…'
    return lines


def line_height(size: int) -> int:
    return int(size * 1.38)


# ---------------- 小部件 ----------------

def rounded(draw, box, radius, fill=None, outline=None, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def status_dot(draw, center, radius, color):
    cx, cy = center
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=color)


def mode_state(modes: dict, mode: str, t):
    """Return the status category and its localized label."""
    raw = str((modes or {}).get(mode, 'stopped'))
    if raw.startswith('error'):
        return 'error', raw.split(':', 1)[-1].strip() or t('state.error')
    if raw.startswith('standby'):
        return 'standby', t('state.standby')
    kind = raw if raw in ('running', 'starting', 'stopping') else 'stopped'
    return kind, t(f'state.{kind}')


def state_color(kind: str):
    return {'running': GREEN_400, 'starting': WARN, 'stopping': WARN, 'error': DANGER}.get(kind, INK_4)


def lang_label(code: str) -> str:
    for c, name in LANGUAGES:
        if c == code:
            return name
    return code or '?'


def fit(text: str, size: int, max_width: float, bold: bool = False) -> str:
    return wrap(text, size, max_width, bold=bold, max_lines=1)[0]


# ---------------- 手腕卡片 ----------------

WRIST_W, WRIST_H = 640, 400
WRIST_PAD = 30
WRIST_BODY_TOP, WRIST_BODY_BOTTOM = 100, WRIST_H - 26


def wrist_scroll_limit(content: str, payload: dict) -> int:
    """他人字幕能往回翻几条。"""
    section = payload.get(content) or {}
    if content == 'others':
        return max(0, len(section.get('lines') or []) - 1)
    return 0


def page_position(content: str, payload: dict, scroll: int):
    """(第几条, 共几条)。他人是正在看的最新一条。"""
    section = payload.get(content) or {}
    if content == 'others':
        total = len(section.get('lines') or [])
        return max(0, total - scroll), total
    return 0, 0


def render_wrist(content: str, payload: dict, connected: bool, side: str, ui_lang: str = 'zh-CN',
                 font_scale: float = 1.0, scroll: int = 0):
    """手腕卡片，只显示（不能点，见 main.OverlayApp._create_overlays）。

    font_scale：正文字号倍数；scroll：他人字幕往旧翻了几条（在菜单页里翻）。
    """
    t = translator(ui_lang)
    img = Image.new('RGBA', (WRIST_W, WRIST_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    rounded(d, (2, 2, WRIST_W - 3, WRIST_H - 3), 40, fill=(250, 252, 249, 240), outline=LINE_STRONG, width=3)
    pad = WRIST_PAD
    fs = max(0.5, float(font_scale or 1.0))

    def sz(n):
        return max(10, int(round(n * fs)))

    modes = payload.get('modes') or {}
    kind, label = mode_state(modes, content, t)
    scroll = max(0, min(int(scroll or 0), wrist_scroll_limit(content, payload)))
    # 顶栏：状态点 + 模式名 …… 状态（翻过页时是「第几条/共几条」） + 译文语言
    status_dot(d, (pad + 10, 46), 8, state_color(kind) if connected else INK_4)
    draw_text(d, (pad + 30, 28), t(f'mode.{content}'), 25, INK, bold=True)
    section = payload.get(content) or {}
    target = section.get('target_language') or ''
    right = WRIST_W - pad
    if target:
        chip = '→ ' + lang_label(target)
        cw = text_width(chip, 18, bold=True) + 26
        rounded(d, (right - cw, 29, right, 63), 17, fill=GREEN_50)
        draw_text(d, (right - cw + 13, 33), chip, 18, PRIMARY, bold=True)
        right -= cw + 12
    state_text = t('state.error') if kind == 'error' else (label if connected else t('conn.no'))
    state_fill = DANGER if kind == 'error' else INK_3
    if scroll and connected and kind == 'running':
        pos, total = page_position(content, payload, scroll)
        state_text, state_fill = f'{pos}/{total}', PRIMARY
    sw = text_width(state_text, 18, bold=state_fill is PRIMARY)
    draw_text(d, (right - sw, 34), state_text, 18, state_fill, bold=state_fill is PRIMARY)
    d.line((pad, 84, WRIST_W - pad, 84), fill=LINE, width=2)

    body_top, body_bottom = WRIST_BODY_TOP, WRIST_BODY_BOTTOM
    width = WRIST_W - pad * 2

    def message(text, color=INK_3):
        y = body_top + 20
        for ln in wrap(text, sz(23), width, max_lines=max(2, int(6 / fs))):
            draw_text(d, (pad, y), ln, sz(23), color)
            y += line_height(sz(23))

    if not connected:
        message(t('wrist.notConnected'))
    elif kind == 'error':
        message(label, DANGER)
    elif kind != 'running':
        message(t('wrist.notStarted', mode=t(f'mode.{content}')))
    elif content == 'self':
        _wrist_self(d, section, pad, body_top, body_bottom, width, t, fs)
    elif content == 'others':
        lines = list(section.get('lines') or [])
        if scroll:
            lines = lines[:len(lines) - scroll]
        _wrist_entries(d, [
            {'badge': it.get('speaker', '?'), 'original': it.get('original', ''),
             'lang': it.get('lang', ''), 'translated': it.get('translated', '')}
            for it in lines
        ], pad, body_top, body_bottom, width, empty=t('wrist.othersEmpty'),
            ongoing=bool(section.get('ongoing')) and not scroll, fs=fs)
    return img


def _wrist_self(d, section, pad, top, bottom, width, t, fs=1.0):
    def sz(n):
        return max(10, int(round(n * fs)))

    original = (section.get('original') or '').strip()
    translated = (section.get('translated') or '').strip()
    if section.get('mic_open') is False and not original:
        y = top + 20
        for ln in wrap(t('wrist.micOff'), sz(23), width):
            draw_text(d, (pad, y), ln, sz(23), INK_3)
            y += line_height(sz(23))
        return
    if not original and not translated:
        draw_text(d, (pad, top + 20), fit(t('wrist.selfEmpty'), sz(23), width), sz(23), INK_4)
        return
    y = top + 6
    for ln in wrap(original + (' …' if section.get('ongoing') else ''), sz(19), width, max_lines=3):
        draw_text(d, (pad, y), ln, sz(19), INK_3)
        y += line_height(sz(19))
    y += 8
    remaining = max(1, int((bottom - y) // line_height(sz(26))))
    for ln in wrap(translated, sz(26), width, bold=True, max_lines=remaining):
        draw_text(d, (pad, y), ln, sz(26), INK, bold=True)
        y += line_height(sz(26))


def _layout_entry(entry, width, small=22, big=30, gap=14):
    badge_w = int(big * 1.45) if entry.get('badge') else 0
    tag = f"  [{entry['lang']}]" if entry.get('lang') else ''
    orig = wrap((entry.get('original') or '') + tag, small, width - badge_w, max_lines=2)
    trans = wrap(entry.get('translated') or '…', big, width - badge_w, bold=True, max_lines=3)
    height = len(orig) * line_height(small) + 4 + len(trans) * line_height(big) + gap
    return orig, trans, badge_w, height, small, big


def _draw_entry(d, entry, layout, x, y):
    orig, trans, badge_w, _h, small, big = layout
    if badge_w:
        r = int(small * 0.78)
        cy = y + line_height(small) / 2
        status_dot(d, (x + r, cy), r, GREEN_100)
        b = str(entry['badge'])[:1]
        draw_text(d, (x + r - text_width(b, small, True) / 2, cy - line_height(small) / 2), b, small, PRIMARY,
                  bold=True)
    tx = x + badge_w
    for ln in orig:
        draw_text(d, (tx, y), ln, small, INK_3)
        y += line_height(small)
    y += 4
    for ln in trans:
        draw_text(d, (tx, y), ln, big, INK, bold=True)
        y += line_height(big)


def _pick_entries(entries, avail, width, newest_last, small=22, big=30, gap=14):
    chosen, used = [], 0
    ordered = reversed(entries) if newest_last else entries
    for entry in ordered:
        layout = _layout_entry(entry, width, small, big, gap)
        if chosen and used + layout[3] > avail:
            break
        if newest_last:
            chosen.insert(0, (entry, layout))
        else:
            chosen.append((entry, layout))
        used += layout[3]
    return chosen


def _wrist_entries(d, entries, pad, top, bottom, width, empty, ongoing=False, newest_last=True, fs=1.0):
    def sz(n):
        return max(10, int(round(n * fs)))

    if not entries:
        y = top + 20
        for ln in wrap(empty, sz(23), width, max_lines=3):
            draw_text(d, (pad, y), ln, sz(23), INK_4)
            y += line_height(sz(23))
        return
    y = top + 4
    for entry, layout in _pick_entries(entries, bottom - top, width, newest_last, small=sz(18), big=sz(24),
                                       gap=sz(12)):
        _draw_entry(d, entry, layout, pad, y)
        y += layout[3]
    if ongoing:
        draw_text(d, (pad + width - 36, bottom - 28), '…', 23, INK_3, bold=True)


# ---------------- 悬浮窗设置 ----------------
def _cm(v):
    return f'{v * 100:.1f} cm'


def _deg(v):
    return f'{v:.0f}°'


def _pct(v):
    return f'{v * 100:.0f}%'


# 调整页的每一行：(设置键, 名字, 细调一步, 粗调一步, 数值格式, 按钮上步长的显示倍数)
DISPLAY_ROWS = [
    ('panel_bg_alpha', 'adj.bgAlpha', 0.05, 0.2, _pct, 100),
    ('wrist_alpha', 'adj.alpha', 0.05, 0.2, _pct, 100),
    ('wrist_font_scale', 'adj.font', 0.1, 0.3, _pct, 100),
]

CONTROLLER_ADJUST_GROUP = ('group.controls', [
    ('ray_pitch_offset', 'adj.rayPitch', 2.0, 10.0, _deg, 1),
])

SPATIAL_ADJUST_GROUP = ('group.viewfinder', [
    ('spatial_offset_x', 'adj.horizontal', 0.01, 0.05, _cm, 100),
    ('spatial_offset_y', 'adj.vertical', 0.01, 0.05, _cm, 100),
])

WRIST_ADJUST_GROUPS = [
    ('group.wristPosition', [
        ('wrist_offset_y', 'adj.vertical', 0.005, 0.02, _cm, 100),
        ('wrist_offset_x', 'adj.horizontal', 0.005, 0.02, _cm, 100),
        ('wrist_offset_z', 'adj.depth', 0.005, 0.02, _cm, 100),
    ]),
    ('group.wristController', [
        ('wrist_along', 'adj.along', 0.005, 0.02, _cm, 100),
        ('wrist_up', 'adj.up', 0.005, 0.02, _cm, 100),
        ('wrist_out', 'adj.out', 0.005, 0.02, _cm, 100),
    ]),
    ('group.angle', [
        ('wrist_roll', 'adj.roll', 5.0, 30.0, _deg, 1),
        ('wrist_pitch', 'adj.pitch', 5.0, 30.0, _deg, 1),
        ('wrist_yaw', 'adj.yaw', 5.0, 30.0, _deg, 1),
        ('wrist_spin', 'adj.spin', 5.0, 30.0, _deg, 1),
    ]),
    CONTROLLER_ADJUST_GROUP,
    SPATIAL_ADJUST_GROUP,
]

SPACE_ADJUST_GROUPS = [
    ('group.position', [
        ('space_x', 'adj.horizontal', 0.01, 0.05, _cm, 100),
        ('space_y', 'adj.vertical', 0.01, 0.05, _cm, 100),
        ('space_z', 'adj.depth', 0.01, 0.05, _cm, 100),
    ]),
    ('group.angle', [
        ('space_pitch', 'adj.pitch', 5.0, 30.0, _deg, 1),
        ('space_yaw', 'adj.yaw', 5.0, 30.0, _deg, 1),
        ('space_roll', 'adj.spin', 5.0, 30.0, _deg, 1),
    ]),
    CONTROLLER_ADJUST_GROUP,
    SPATIAL_ADJUST_GROUP,
]


def adjust_groups(mount):
    return SPACE_ADJUST_GROUPS if mount == 'space' else WRIST_ADJUST_GROUPS


UNIFIED_SIZE = (1024, 880)
SELF_TRANSLATION_FIELDS = ('original', 'translated', 'reverse_translated')
UNIFIED_BUTTONS = {
    'confirm': (24, 808, 180, 868),
    'clear': (192, 808, 342, 868),
    'undo': (354, 808, 516, 868),
    'reverse': (528, 808, 736, 868),
    'mode': (748, 808, 1000, 868),
    'lock': (560, 16, 698, 68),
    'settings': (708, 16, 868, 68),
    'hide': (878, 16, 1000, 68),
    'upper_prev': (810, 98, 860, 148),
    'upper_next': (932, 98, 982, 148),
    'dictation': (646, 466, 808, 516),
    'keyboard': (820, 466, 982, 516),
    'self_prev': (462, 466, 512, 516),
    'self_next': (584, 466, 634, 516),
}
# Legacy palette constants retained for external callers.
UNIFIED_BLUE = (112, 215, 255, 255)
UNIFIED_YELLOW = (255, 220, 112, 255)
SETTINGS_TABS = ('translate', 'overlay', 'pose')


def lane_enabled(payload, settings, lane):
    enabled = (payload.get('toggles') or {}).get(lane, True)
    return bool(enabled and (lane != 'screenshot' or settings.get('spatial_enabled', True)))


def _hit_boxes(buttons, boxes):
    return [(*boxes[key], key, action) for key, (_, action, _) in buttons.items()]


def _translation_settings(payload, settings, t, button, text, busy, cards):
    for lane, mode, title, y in (
        ('self', 'self', 'unified.self', 188), ('others', 'others', 'unified.others', 280),
        ('screenshot', 'spatial', 'hud.screenshotTitle', 372),
    ):
        cards.append((24, y, 1000, y + 80))
        enabled = lane_enabled(payload, settings, lane)
        changing = _lane_busy(lane, busy)
        button('lane_' + lane, (40, y + 12, 510, y + 68), t(title), ('toggle_lane', lane), enabled,
               busy=changing, kind='switch')
        code = (payload.get(mode) or {}).get('target_language') or 'zh-CN'
        text(548, y + 25, 170, t('label.to'), 20)
        button('lang_' + mode, (732, y + 12, 982, y + 68), lang_label(code), ('menu', ('lang', mode)),
               busy=f'lang:{mode}' in busy, kind='dropdown')

    cards.append((24, 474, 1000, 750))
    text(48, 496, 430, t('hud.ocr'), 24)
    current = (payload.get('spatial') or {}).get('ocr_provider') or 'cloud'
    for i, provider in enumerate(('cloud', 'local')):
        active = current == provider
        x = 574 + i * 206
        key = 'ocr_current' if active else 'spatial_ocr_provider'
        button(key, (x, 487, x + 202, 541), t('hud.' + provider),
               None if active else ('spatial_ocr_provider', provider), active,
               kind='segment', busy='spatial-ocr-provider' in busy)
    text(48, 552, 918, t('spatial.hint'), 18, 2)
    sync = bool(payload.get('sync_vrc_mic_state'))
    button('mic_sync', (40, 615, 982, 673), t('label.micSync'), ('toggle_vrc_mic_sync',), sync,
           busy='mic-sync' in busy, kind='switch')
    confirm = bool(payload.get('self_confirm_mode'))
    available = payload.get('self_confirm_supported', True) or confirm
    button('confirm_mode', (40, 681, 982, 739), t('hud.confirm' if available else 'confirm.unsupported'),
           ('confirm_mode', not confirm) if available else None, confirm, busy='self-confirm-mode' in busy, kind='switch')


def _adjustment_rows(rows, settings, t, button, text, top, meters, display=False):
    for i, (key, label_key, fine, coarse, fmt, shown) in enumerate(rows):
        y = top + 76 * i
        value = float(settings[key])
        text(48, y + (1 if display else 11), 281, t(label_key), 22)
        if display:
            lo, hi = LIMITS[key]
            meters.append(((48, y + 42, 300, y + 47), (value - lo) / (hi - lo)))
        text(550, y, 188, fmt(value), 23, style='value')
        for j, (x, step) in enumerate(zip((338, 444, 752, 858), (-coarse, -fine, fine, coarse))):
            sign = '+' if step > 0 else '−'
            unit = '°' if fmt == _deg else ''
            button(f'adjust_{key}_{j}', (x, y, x + 94, y + 54),
                   f'{sign}{abs(step) * shown:g}{unit}', ('adjust', key, step))


def _overlay_settings(settings, t, button, text, cards, meters):
    mount = settings['mount']
    space = mount == 'space'
    cards.extend(((24, 187, 1000, 331), (24, 346, 1000, 662)))
    for i, option in enumerate(MOUNTS):
        x = 40 + i * 317
        button('mount_' + option, (x, 200, x + 310, 254), t('unified.' + option), ('mount', option),
               mount == option, kind='segment')
    button('overlay_visible', (40, 266, 338, 320), t('hud.hide'), ('toggle', 'overlay_visible'),
           not settings['overlay_visible'], kind='switch')
    if space:
        button('space_locked', (354, 266, 658, 320), t('hud.lockSpace'), ('lock',),
               settings['space_locked'], kind='switch')
        button('space_follow_head_y', (670, 266, 984, 320), t('hud.follow'), ('toggle', 'space_follow_head_y'),
               settings['space_follow_head_y'], kind='switch')
    else:
        button('gaze_only', (354, 266, 984, 320), t('hud.gaze'), ('toggle', 'gaze_only'),
               settings['gaze_only'], kind='switch')
    width = ('space_width', 'adj.size', 0.01, 0.05, _cm, 100) if space else (
        'wrist_width', 'adj.size', 0.005, 0.02, _cm, 100)
    _adjustment_rows((width, *DISPLAY_ROWS), settings, t, button, text, 366, meters, display=True)
    button('reset_pose', (32, 688, 300, 746), t('btn.resetPose'), ('reset_pose',))


def _pose_settings(settings, ui_lang, group, t, button, text, cards, meters):
    groups = adjust_groups(settings['mount'])
    group = max(0, min(group, len(groups) - 1))
    name, rows = groups[group]
    cards.extend(((24, 184, 1000, 650), (24, 674, 1000, 770)))
    text(48, 203, 643, t(name), 26, style='heading')
    text(804, 199, 84, f'{group + 1}/{len(groups)}', 22, style='counter')
    button('adjust_prev', (739, 198, 795, 250), '‹', ('adjust_group', -1) if group else None)
    button('adjust_next', (900, 198, 956, 250), '›', ('adjust_group', 1) if group + 1 < len(groups) else None)
    _adjustment_rows(rows, settings, t, button, text, 274, meters)
    if name == 'group.viewfinder':
        button('reset_spatial_offset', (48, 450, 440, 510), t('btn.recenterViewfinder'), ('reset_spatial_offset',))
    title = 'card.spaceAdjust' if settings['mount'] == 'space' else 'card.wristAdjust'
    text(48, 570, 640, t(title + '.hint'), 19, 2)
    button('reset_pose', (732, 573, 970, 631), t('btn.resetPose'), ('reset_pose',))
    button('ui_language', (40, 693, 319, 751), t('hud.interface'), ('menu', ('ui_lang',)), kind='dropdown')
    for i, (code, language) in enumerate(UI_LANGUAGE_NAMES.items()):
        x = 340 + i * 161
        button('ui_' + code, (x, 693, x + 155, 751), language, ('ui_lang', code), ui_lang == code, kind='segment')


def _settings_picker(menu, payload, ui_lang, t):
    if menu == ('ui_lang',):
        options = list(UI_LANGUAGE_NAMES.items())
        current = ui_lang
    else:
        options = LANGUAGES
        current = (payload.get(menu[1]) or {}).get('target_language') or 'zh-CN'
    columns = 2 if menu == ('ui_lang',) else 3
    cell_width, height, gap = 234, 72, 14
    rows = len(options) // columns
    grid_width = columns * cell_width + (columns - 1) * gap
    grid_height = rows * height + (rows - 1) * gap
    left = (UNIFIED_SIZE[0] - grid_width) // 2
    top = (UNIFIED_SIZE[1] - grid_height) // 2 + 30
    buttons, boxes, dismiss = {}, {}, []
    width, panel_height = UNIFIED_SIZE

    def outside(x0, y0, x1, y1):
        dismiss.append((x0, y0, x1, y1, 'dismiss_menu', ('close_menu',)))

    # Tile the area outside the options with dismiss hits. Underlying controls are modal.
    outside(0, 0, width, top)
    for row in range(rows):
        y = top + row * (height + gap)
        x = left
        outside(0, y, x, y + height)
        for col in range(columns):
            code, name = options[row * columns + col]
            key = 'pick_' + code
            buttons[key] = (name, (*menu, code), code == current)
            boxes[key] = (x, y, x + cell_width, y + height)
            if col + 1 < columns:
                outside(x + cell_width, y, x + cell_width + gap, y + height)
            x += cell_width + gap
        outside(x - gap, y, width, y + height)
        if row + 1 < rows:
            outside(0, y + height, width, y + height + gap)
    outside(0, top + grid_height, width, panel_height)
    return {
        'box': (left - 24, top - 66, left + grid_width + 24, top + grid_height + 24),
        'title': t('settings.pickInterface' if menu == ('ui_lang',) else 'settings.pickTarget'),
        'buttons': buttons, 'button_boxes': boxes,
    }, _hit_boxes(buttons, boxes) + dismiss


def _settings_view(payload, ui_lang, bg_alpha, settings, link_state, tab, menu, group):
    t = translator(ui_lang)
    labels, buttons, boxes, kinds = [], {}, {}, {}
    cards, meters, label_styles = [], [], []

    def text(x, y, width, label, size, lines=1, style='label'):
        labels.append((x, y, width, label, size, lines))
        label_styles.append(style)

    def button(key, box, label, action, active=False, *, busy=False, kind='pill'):
        buttons[key] = (label + '…' if busy else label, None if busy else action, active)
        boxes[key] = box
        kinds[key] = kind

    button('settings', UNIFIED_BUTTONS['settings'], t('unified.subtitles'), ('settings_toggle',), True)
    button('hide', UNIFIED_BUTTONS['hide'], t('unified.hidePanel'), ('panel_collapsed', True))
    if settings['mount'] == 'space':
        locked = settings['space_locked']
        button('lock', UNIFIED_BUTTONS['lock'], t('unified.locked' if locked else 'unified.lock'), ('lock',), locked)
    for i, name in enumerate(SETTINGS_TABS):
        x = 30 + 323 * i
        button('tab_' + name, (x, 96, x + 318, 155), t('settings.tab.' + name),
               ('settings_tab', name), name == tab, kind='segment')

    if tab == 'translate':
        _translation_settings(payload, settings, t, button, text, link_state.get('busy') or (), cards)
    elif tab == 'overlay':
        _overlay_settings(settings, t, button, text, cards, meters)
    else:
        _pose_settings(settings, ui_lang, group, t, button, text, cards, meters)
    connected = link_state.get('connected', False)
    notice = link_state.get('toast') or ('' if connected else t('notice.disconnected'))
    if notice:
        text(54, 792, 917, t(notice[5:]) if notice.startswith('i18n:') else notice, 20, 2, style='notice')

    header = _header(payload, settings, t, connected, link_state.get('busy') or (), buttons, boxes)
    picker_open = any(action == ('menu', menu) for _, action, _ in buttons.values())
    popup, hits = _settings_picker(menu, payload, ui_lang, t) if picker_open else (None, _hit_boxes(buttons, boxes))
    return {
        'mode': 'settings', 'settings_tab': tab, 'cards': cards, 'meters': meters, 'kinds': kinds,
        'label_styles': label_styles, 'header': header,
        'notice_color': hud.CORAL if notice == 'i18n:toast.failed' else hud.AMBER if not connected else hud.REVERSE, 'labels': labels, 'popup': popup,
        'buttons': buttons, 'button_boxes': boxes, 'hits': hits, 'bg_alpha': bg_alpha, 'ui_lang': ui_lang,
    }


def _header(payload, settings, t, connected, busy, buttons, boxes):
    lanes = [(t('hud.' + key), lane_enabled(payload, settings, key)) for key in ('self', 'others', 'screenshot')]
    right = min(boxes[key][0] for key in ('lock', 'settings') if key in boxes) - 10
    offline = t('hud.offline')
    if connected:
        locked = bool(settings.get('header_toggles_locked', False))
        boxes['header_lanes_lock'] = (right - 46, 17, right, 65)
        buttons['header_lanes_lock'] = ('', ('toggle', 'header_toggles_locked'), locked)
        right -= 52
        for lane, (label, active) in reversed(list(zip(('self', 'others', 'screenshot'), lanes))):
            changing = _lane_busy(lane, busy)
            label += '…' if changing else ''
            width = round(text_width(label, 22, True)) + 36
            key = 'header_lane_' + lane
            boxes[key] = (right - width, 17, right, 65)
            buttons[key] = (label, None if locked or changing else ('toggle_lane', lane), active)
            right -= width + 6
    return {'brand': t('app.name'), 'connected': connected, 'offline': offline, 'lanes': lanes,
            'brand_right': right if connected else right - round(text_width(offline, 17, True)) - 44}


def _lane_busy(lane, busy):
    return any(key.startswith('toggles:') and lane in key[8:].split(',') for key in busy)


OWN_TEXT_WIDTH = 928
UPPER_TEXT_WIDTH = 870
UPPER_BODY_Y = 169
OWN_BODY_Y = 535
ENTRY_GAP = 14


def _unified_rows(text, size, color, width=OWN_TEXT_WIDTH):
    bold = color == hud.WHITE
    return [(size, [(line, color, False)]) for line in wrap(text, size, width, bold=bold)] if text else []


def _upper_pages(entries, small, big, empty):
    # Keep a speaker and their translation together when the pair fits on a page.
    # Repeat the badge on continuations of a single long result.
    capacity = 438 - UPPER_BODY_Y - 8
    pages, rows, badges, used = [], [], {}, 0
    for entry in entries:
        lines = (_unified_rows(entry.get('original'), small, hud.SLATE, UPPER_TEXT_WIDTH)
                 + _unified_rows(entry.get('translated'), big, hud.WHITE, UPPER_TEXT_WIDTH))
        if not lines:
            continue
        height = sum(line_height(size) + 5 for size, _ in lines)
        if rows and used + ENTRY_GAP + min(height, capacity) > capacity:
            pages.append((rows, badges))
            rows, badges, used = [], {}, 0
        for i, row in enumerate(lines):
            stride = line_height(row[0]) + 5
            if rows and used + stride > capacity:
                pages.append((rows, badges))
                rows, badges, used = [], {}, 0
            if not rows or i == 0:
                badges[len(rows)] = str(entry.get('speaker') or '?')
                if rows:
                    used += ENTRY_GAP
            rows.append(row)
            used += stride
    if not pages and not rows:
        rows = _unified_rows(empty, small, hud.SLATE)
    return pages + [(rows, badges)]


def _pending_rows(text, correction, size):
    tokens = correction.get('diff') or []
    if ''.join(token['text'] for token in tokens if token['op'] != 'delete') != text:
        return _unified_rows(text, size, hud.AMBER)
    colors = {'insert': hud.AMBER, 'delete': hud.CORAL}
    rows, row, used = [], [], 0.0
    for token in tokens:
        op = token['op']
        color = colors.get(op, hud.WHITE)
        chunk = ''
        for char in token['text']:
            width = _char_width(char, size, color == hud.WHITE)
            if char == '\n' or used + width > OWN_TEXT_WIDTH:
                if chunk:
                    row.append((chunk, color, op == 'delete'))
                    chunk = ''
                rows.append((size, row))
                row, used = [], 0.0
                if char == '\n':
                    continue
            chunk += char
            used += width
        if chunk:
            row.append((chunk, color, op == 'delete'))
    rows.append((size, row))
    return rows


def _unified_pages(rows, height):
    pages, page, used = [], [], 0
    for row in rows:
        stride = line_height(row[0]) + 5
        if page and used + stride > height:
            pages.append(page)
            page, used = [], 0
        page.append(row)
        used += stride
    return pages + [page]


def unified_view(payload, ui_lang, scale, scroll, self_page, *, mount=None, space_locked=False,
                 bg_alpha=0.85, keyboard_open=False, settings_open=False, settings_tab='translate',
                 settings_menu=None, adjust_group=0, settings_data=None, link_state=None):
    """Build render data and ordered (x0, y0, x1, y1, key, action) hit boxes."""
    if settings_open:
        settings = {**DEFAULTS, **(settings_data or {})}
        if mount is not None:
            settings.update(mount=mount, space_locked=space_locked)
        tab = settings_tab if settings_tab in SETTINGS_TABS else 'translate'
        return _settings_view(payload, normalize(ui_lang), bg_alpha, settings, link_state or {}, tab,
                              settings_menu, adjust_group)
    t = translator(ui_lang)
    section = payload.get('self') or {}
    pending = section.get('pending') or ''
    correction = section.get('pending_correction') or {}
    conn_mode = payload.get('self_confirm_mode')
    reverse_mode = payload.get('reverse_translation_enabled')
    link = link_state or {}
    busy = link.get('busy') or ()
    supported = payload.get('self_confirm_supported', True)
    status = section.get('confirm_status')
    dictation = section.get('dictation_status') or 'idle'
    preview = section.get('dictation_preview') or ''
    small, big = max(15, round(24 * scale)), max(19, round(32 * scale))
    others = payload.get('others') or {}
    entries = list(others.get('lines') or [])
    lines = reversed(entries[:max(0, len(entries) - scroll)])
    upper = _upper_pages(lines, small, big, t('wrist.othersEmpty'))
    draft_active = bool(dictation == 'idle' and (pending or section.get('pending_http')))
    if dictation == 'listening':
        own_rows = _unified_rows(preview or t('dictation.listeningHint'), big, hud.WHITE)
    elif pending:
        own_rows = _pending_rows(pending, correction, big)
    else:
        entries = list(section.get('history') or ())
        live = {field: section.get(field) or '' for field in SELF_TRANSLATION_FIELDS}
        if any(live.values()) and (not entries or any(
                value != (entries[0].get(field) or '') for field, value in live.items())):
            entries.insert(0, live)
        own_rows = []
        for entry in entries:
            own_rows += _unified_rows(entry.get('original'), small, hud.SLATE)
            own_rows += _unified_rows(entry.get('translated'), big, hud.WHITE)
            if reverse_mode is not False:
                own_rows += _unified_rows(entry.get('reverse_translated'), small, hud.REVERSE)
    if not own_rows:
        own_rows = _unified_rows(t('wrist.micOff' if section.get('mic_open') is False else 'wrist.selfEmpty'),
                                 small, hud.SLATE)
    message = {
        'sending': 'confirm.sending', 'sent': 'confirm.sent',
        'primary_failed': 'confirm.failed', 'secondary_failed': 'confirm.failed',
        'reverse_failed': 'confirm.failed', 'translation_failed': 'confirm.failed',
        'send_failed': 'confirm.sendFailed',
    }.get(status)
    if not message:
        message = {
            'waiting': 'confirm.continue', 'processing': 'confirm.editing', 'failed': 'confirm.editFailed',
            'applied': 'confirm.edited',
        }.get(correction.get('status'))
    if section.get('pending_http'):
        message = 'confirm.loading'
    message = payload.get('_confirm_notice') or message
    own = _unified_pages(own_rows, (754 if message else 786) - OWN_BODY_Y)
    si = max(0, min(self_page, len(own) - 1))
    actions = {}

    def button(key, label, action=None, active=False):
        actions[key] = (label, action, active)

    page_index = max(0, min(int(payload.get('_upper_page', 0)), len(upper) - 1))
    for name, index, count in (('upper', page_index, len(upper)), ('self', si, len(own))):
        if count > 1:
            button(name + '_prev', '‹', ('panel_page', name, index - 1) if index > 0 else None)
            button(name + '_next', '›', ('panel_page', name, index + 1) if index + 1 < count else None)
    target = (section.get('pending_id'), section.get('pending_revision'))
    valid = bool(target[0] and target[1] and not section.get('pending_http'))
    editable = (valid and dictation == 'idle' and not section.get('pending_editing')
                and ((supported and conn_mode) or bool(section.get('pending_manual'))))
    can_send = (editable and bool(pending) and status != 'sending'
                and correction.get('status') not in ('waiting', 'processing'))
    button('confirm', t('hud.send'), ('pending', 'confirm', *target) if can_send else None, can_send)
    button('clear', t('confirm.clear'), ('pending', 'clear', *target) if editable else None)
    button('undo', t('confirm.undo'),
           ('pending', 'undo', *target) if editable and correction.get('can_undo') else None)
    reverse_busy = 'reverse-translation-mode' in busy
    button('reverse', t('hud.reverse') + ('…' if reverse_busy else ''),
           ('reverse_mode', not reverse_mode) if type(reverse_mode) is bool and not reverse_busy else None,
           bool(reverse_mode))
    button('mode', t('hud.confirm') if supported else t('hud.confirmUnavailable'),
           ('confirm_mode', not conn_mode)
           if dictation == 'idle' and (supported or conn_mode) and conn_mode is not None
           and 'self-confirm-mode' not in busy else None,
           bool(conn_mode))
    if mount == 'space':
        button('lock', t('unified.locked' if space_locked else 'unified.lock'), ('lock',), space_locked)
    button('settings', t('unified.settings'), ('settings_toggle',))
    button('hide', t('unified.hidePanel'), ('panel_collapsed', True))
    button('keyboard', t('unified.keyboard'), ('keyboard_toggle',), bool(keyboard_open))
    dictation_label = {'listening': '.stop', 'thinking': '.thinking'}.get(dictation, '')
    self_running = (payload.get('modes') or {}).get('self') == 'running'
    button('dictation', t('unified.dictation' + dictation_label),
           ('dictation_toggle',) if dictation == 'listening' or (
               supported and self_running and dictation != 'thinking') else None,
           dictation == 'listening')
    boxes = {key: UNIFIED_BUTTONS[key] for key in actions}
    header = _header(payload, settings_data or {}, t, link.get('connected', bool(payload)), busy, actions, boxes)
    return {
        'mode': 'subtitles',
        'header': header,
        'targets': tuple(lang_label(part['target_language']) if part.get('target_language') else ''
                         for part in (others, section)),
        'pending': draft_active,
        'status_color': (hud.CORAL if message in ('confirm.failed', 'confirm.sendFailed', 'confirm.editFailed',
                                                  'confirm.error') else hud.AMBER if message == 'confirm.stale'
                         else hud.REVERSE),
        'titles': (t('unified.others'), t('hud.draft' if draft_active else 'unified.self')),
        'status': t(message) if message else '',
        'upper': upper[page_index][0], 'badges': upper[page_index][1], 'own': own[si], 'buttons': actions,
        'kinds': {'reverse': 'switch', 'mode': 'switch'},
        'button_boxes': boxes, 'hits': _hit_boxes(actions, boxes),
        'pages': ((page_index, len(upper)), (si, len(own))),
        'bg_alpha': bg_alpha, 'ui_lang': ui_lang,
    }


UNIFIED_RESTORE_SIZE = (240, 84)


@lru_cache(maxsize=128)
def _round_mask(width, height, radius, inset):
    # Fractional inset allows a 1.5px glass edge without scaling the text layer.
    mask = Image.new('L', (width * 2, height * 2))
    margin = round(inset * 2)
    ImageDraw.Draw(mask).rounded_rectangle((margin, margin, mask.width - margin - 1, mask.height - margin - 1),
                                           radius=max(0, 2 * radius - margin), fill=255)
    return mask.resize((width, height), Image.Resampling.LANCZOS)


def _plate(draw, box, radius, fill, border=None, thickness=1):
    x, y, right, bottom = map(round, box)
    shape = (right - x, bottom - y, radius)
    draw.bitmap((x, y), _round_mask(*shape, 0), fill=border or fill)
    if border and min(shape[:2]) > 2 * thickness:
        draw.bitmap((x, y), _round_mask(*shape, thickness), fill=fill)


def _center_text(draw, box, label, size, color, bold=False, left=False):
    x, y, right, bottom = box
    width = text_width(label, size, bold)
    # Use a fixed font baseline so values, labels and scripts share the same optical center.
    draw_text(draw, (x if left else (x + right - width) / 2, (y + bottom - size * 1.32) / 2),
              label, size, color, bold)


def _fitted(label, size, width, bold):
    while size > 16 and text_width(label, size, bold) > width:
        size -= 1
    return fit(label, size, width, bold), size


def _shell(view):
    image = Image.new('RGBA', UNIFIED_SIZE)
    d = ImageDraw.Draw(image)
    # White at 36/255 over obsidian. Use the blended RGB so the border shares shell opacity.
    _plate(d, (0, 0, *UNIFIED_SIZE), 24, hud.SHELL, (47, 51, 58))
    d.line((24, 2, 1000, 2), fill=(38, 45, 54))
    d.line((24, 81, 1000, 81), fill=(42, 50, 62))
    header = view['header']
    connected = header['connected']
    _plate(d, (27, 32, 47, 52), 10, hud.SELECTED if connected else (69, 53, 25))
    _plate(d, (32, 37, 42, 47), 5, hud.MINT if connected else hud.AMBER)
    brand, size = _fitted(header['brand'], 26, max(0, header['brand_right'] - 62), True)
    _center_text(d, (56, 12, header['brand_right'], 72), brand, size, hud.WHITE, True, left=True)
    if not connected:
        x = round(70 + text_width(brand, size, True))
        w = round(text_width(header['offline'], 17, True)) + 35
        _plate(d, (x, 26, x + w, 58), 16, hud.CARD, hud.EDGE)
        _plate(d, (x + 9, 38, x + 17, 46), 4, hud.AMBER)
        _center_text(d, (x + 23, 26, x + w, 58), header['offline'], 17, hud.AMBER, True, left=True)
    return image


def _card(draw, box):
    # White at 24/255 over the elevated surface.
    _plate(draw, box, 16, hud.CARD, (43, 49, 60), 1.5)


def _button_image(key, item, box, kind, hover):
    label, action, active = item
    w, h = box[2] - box[0], box[3] - box[1]
    image = Image.new('RGBA', (w, h))
    d = ImageDraw.Draw(image)
    hovered = key == hover
    enabled = action is not None
    color = hud.WHITE if enabled or active else hud.SLATE
    fill, edge = hud.CONTROL, hud.EDGE
    if key == 'header_lanes_lock':
        fill = hud.AMBER if active else hud.SELECTED if hovered else hud.CONTROL
        _plate(d, (0, 0, w, h), 23, fill, hud.MINT if hovered else hud.AMBER if active else hud.EDGE)
        hud.icon(d, (w / 2, h / 2), 'lock' if active else 'unlock', 24, hud.SHELL if active else hud.WHITE)
        return image
    if key.startswith('header_lane_'):
        edge = hud.MINT if hovered and enabled else hud.EDGE
        _plate(d, (0, 0, w, h), 24, hud.SELECTED if active else hud.CARD, edge, 2 if hovered and enabled else 1)
        _plate(d, (10, 19, 20, 29), 5, hud.MINT if active else hud.SLATE)
        _center_text(d, (26, 0, w, h), label, 22, hud.REVERSE if active else hud.SLATE, True, left=True)
        return image
    if kind == 'segment' and not active:
        fill, edge = hud.CARD, None
    if active and kind != 'switch':
        fill, edge, color = hud.SELECTED, (57, 129, 103), hud.REVERSE
    if key == 'confirm' and enabled:
        fill, edge, color = (31, 122, 77), (16, 185, 129), hud.WHITE
    if hovered:
        fill, edge = ((30, 78, 65), hud.MINT) if enabled else (hud.CONTROL, hud.SLATE)
    _plate(d, (0, 0, w, h), min(26, h // 2), fill, edge, 2 if hovered else 1)
    middle = h / 2

    if key.endswith(('_prev', '_next')):
        hud.icon(d, (w / 2, middle), 'left' if key.endswith('_prev') else 'right', 21, color)
        return image

    icons = {'settings': 'gear', 'hide': 'hide', 'keyboard': 'keyboard', 'dictation': 'mic',
             'lock': 'lock' if active else 'unlock', 'confirm': 'check'}
    icon = icons.get(key)
    size = 21 if key in ('settings', 'lock', 'hide', 'keyboard', 'dictation') else 23
    bold = active or key in ('confirm', 'settings') or kind == 'segment'
    if kind == 'switch':
        image.alpha_composite(hud.switch(active, enabled), (w - 63, (h - 25) // 2))
        label, size = _fitted(label, size, w - 106, bold)
        _center_text(d, (22, 0, w - 78, h), label, size, color, bold, left=True)
    elif kind == 'dropdown':
        hud.icon(d, (w - 27, middle), 'down', 17, hud.REVERSE)
        label, size = _fitted(label, size, w - 65, bold)
        _center_text(d, (21, 0, w - 44, h), label, size, color, bold, left=True)
    else:
        checked = active and key.startswith('pick_')
        if checked:
            icon = 'check'
        space = 32 if icon else 0
        label, size = _fitted(label, size, w - 22 - space, bold)
        start = (w - text_width(label, size, bold) - space) / 2
        if icon:
            hud.icon(d, (start + 11, middle), icon, 22, hud.MINT if checked else color)
        _center_text(d, (start + space, 0, w, h), label, size, color, bold, left=True)
    return image


def _fade(image, opacity):
    if opacity < 1:
        image.putalpha(image.getchannel('A').point(lambda a: round(a * opacity)))
    return image


def _paint_buttons(image, view, hover, opacity=1.0):
    for key, item in view['buttons'].items():
        alpha = opacity
        if key == 'confirm' and item[1]:
            alpha = 1.0
        elif hover == key and (not key.startswith('header_lane') or (opacity and item[1])):
            alpha = max(alpha, 0.85)
        if alpha:
            box = view['button_boxes'][key]
            kind = view.get('kinds', {}).get(key, 'pill')
            tile = _button_image(key, item, box, kind, hover)
            image.alpha_composite(_fade(tile, alpha), box[:2])


def render_unified_restore_button(ui_lang, hover=False, panel_bg_alpha=0.85):
    image = Image.new('RGBA', UNIFIED_RESTORE_SIZE)
    draw = ImageDraw.Draw(image)
    alpha = round(255 * max(panel_bg_alpha, 0.92 if hover else 0.40))
    fill = hud.SELECTED if hover else hud.SHELL
    _plate(draw, (1, 1, image.width - 1, image.height - 1), 41, (*fill[:3], alpha), hud.MINT, 3 if hover else 2)
    label = translator(ui_lang)('unified.restore')
    start = (image.width - 40 - text_width(label, 28, True)) / 2
    hud.icon(draw, (start + 14, 42), 'expand', 28, hud.MINT)
    draw_text(draw, (start + 40, (84 - 28 * 1.32) / 2), label, 28, hud.WHITE, True,
              stroke_width=2, stroke_fill=hud.STROKE)
    return image


def _render_settings(view, hover):
    image = _shell(view)
    d = ImageDraw.Draw(image)
    _plate(d, (24, 90, 1000, 162), 31, (10, 15, 23), (46, 55, 67))
    for box in view['cards']:
        _card(d, box)
    for (x, y, right, bottom), value in view['meters']:
        _plate(d, (x, y, right, bottom), 3, hud.EDGE)
        end = round(x + (right - x) * min(1, max(0, value)))
        if end > x:
            _plate(d, (x, y, end, bottom), 3, hud.MINT)
    for (x, y, width, label, size, lines), style in zip(view['labels'], view['label_styles']):
        if style in ('value', 'counter'):
            box = (x, y, x + width, y + 54)
            if style == 'value':
                _plate(d, box, 20, (12, 19, 28))
            _center_text(d, box, label, size, hud.WHITE, True)
            continue
        ink = hud.WHITE if style == 'heading' or size >= 22 else hud.SLATE
        if style == 'notice':
            _card(d, (24, 780, 1000, 861))
            ink = view['notice_color']
            status_dot(d, (39, y + 17), 4, ink)
        for line in wrap(label, size, width, bold=style == 'heading', max_lines=lines):
            draw_text(d, (x, y), line, size, ink, bold=style == 'heading')
            y += line_height(size)
    popup = view['popup']
    _paint_buttons(image, view, None if popup else hover)
    _fade(image, max(0.90, view['bg_alpha']))
    if popup:
        scrim = Image.new('RGBA', UNIFIED_SIZE, (0, 3, 9, 166))
        scrim.putalpha(image.getchannel('A').point(lambda a: round(a * 0.65)))
        image.alpha_composite(scrim)
        d = ImageDraw.Draw(image)
        x, y, r, b = popup['box']
        _plate(d, (x - 4, y + 6, r + 4, b + 10), 24, (8, 12, 19, 245))
        _plate(d, (x, y, r, b), 22, (28, 38, 51), (74, 91, 108), 1.5)
        _plate(d, (x + 24, y + 23, x + 28, y + 47), 2, hud.MINT)
        draw_text(d, (x + 42, y + 15), popup['title'], 26, hud.WHITE, bold=True)
        _paint_buttons(image, popup, hover)
    return image


def _section_header(d, view, area, index):
    upper = index == 0
    x, top, right, _ = area
    cy = top + 37
    accent = hud.SKY if upper else hud.AMBER if view['pending'] else hud.MINT
    _plate(d, (x + 1, cy - 16, x + 5, cy + 16), 2, accent)
    title = view['titles'][index]
    target = view['targets'][index]
    keys = ('upper_prev',) if upper else ('self_prev', 'dictation')
    limit = min((view['button_boxes'][key][0] - 12 for key in keys if key in view['buttons']), default=right - 20)
    chip_width = min(159, round(text_width(target, 18) + 46)) if target else 0
    title, size = _fitted(title, 27, limit - 48 - chip_width - 14, True)
    _center_text(d, (40, cy - 25, limit, cy + 25), title, size, hud.WHITE, True, left=True)
    if target:
        start = round(54 + text_width(title, size, True))
        _plate(d, (start, cy - 16, start + chip_width, cy + 16), 16, hud.CONTROL)
        hud.icon(d, (start + 17, cy), 'arrow', 16, accent)
        _center_text(d, (start + 32, cy - 16, start + chip_width, cy + 16),
                     fit(target, 18, chip_width - 39), 18, hud.WHITE, left=True)
    page, count = view['pages'][index]
    if count > 1:
        prev = view['button_boxes']['upper_prev' if upper else 'self_prev']
        nxt = view['button_boxes']['upper_next' if upper else 'self_next']
        label, size = _fitted(f'{page + 1}/{count}', 20, nxt[0] - prev[2] - 4, False)
        _center_text(d, (prev[2], prev[1], nxt[0], prev[3]), label, size, hud.SLATE)
    d.line((x + 24, cy + 37, right - 24, cy + 37), fill=(39, 49, 63))


def render_unified(view, hover=None):
    if view['mode'] == 'settings':
        return _render_settings(view, hover)
    opacity = float(view['bg_alpha'])
    if opacity:
        image = _shell(view)
        d = ImageDraw.Draw(image)
        for index, area in enumerate(((16, 86, 1008, 442), (16, 454, 1008, 794))):
            _card(d, area)
            _section_header(d, view, area, index)
        _fade(image, opacity)
    else:
        image = Image.new('RGBA', UNIFIED_SIZE)
    d = ImageDraw.Draw(image)
    stroke = {'stroke_width': 2, 'stroke_fill': hud.STROKE} if opacity < 0.55 else {}
    for upper, rows, y in ((True, view['upper'], UPPER_BODY_Y), (False, view['own'], OWN_BODY_Y)):
        for i, (size, parts) in enumerate(rows):
            x = 95 if upper and view['badges'] else 46
            if upper and i in view['badges']:
                if i:
                    y += ENTRY_GAP
                badge = view['badges'][i]
                if opacity:
                    tile = Image.new('RGBA', (38, 38))
                    _plate(ImageDraw.Draw(tile), (0, 0, 38, 38), 19, (25, 59, 77), (46, 95, 117))
                    image.alpha_composite(_fade(tile, opacity), (44, y + 1))
                badge = fit(badge, 20, 32, True)
                draw_text(d, (63 - text_width(badge, 20, True) / 2, y + 5), badge, 20, hud.SKY, True, **stroke)
            for text, ink, deleted in parts:
                bold = ink == hud.WHITE
                end = draw_text(d, (x, y), text, size, ink, bold=bold, **stroke)
                if deleted:
                    d.line((x, y + size * 0.72, end, y + size * 0.72), fill=ink, width=2)
                x = end
            y += line_height(size) + 5
    if view['status']:
        draw_text(d, (46, 756), fit(view['status'], 20, OWN_TEXT_WIDTH), 20, view['status_color'], **stroke)
    _paint_buttons(image, view, hover, opacity)
    return image


def render_spatial_frame(width, height, distance, progress=0.0, resizing=False):
    img = Image.new('RGBA', (640, 384))
    draw = ImageDraw.Draw(img)
    border = hud.MINT
    _plate(draw, (3, 3, 637, 381), 12, (*hud.SHELL[:3], 36 if resizing else 0), border, 3)
    if resizing:
        for x, dx in ((8, 1), (631, -1)):
            for y, dy in ((8, 1), (375, -1)):
                draw.line((x + 32 * dx, y, x, y, x, y + 26 * dy), fill=border, width=7, joint="curve")
        crosshair = (*hud.MINT[:3], 155)
        draw.line((309, 192, 331, 192), fill=crosshair, width=2)
        draw.line((320, 181, 320, 203), fill=crosshair, width=2)
    label = f'{width:.2f} × {height:.2f} m  ·  {distance:.2f} m'
    text_x = (img.width - text_width(label, 22, True)) / 2
    _plate(draw, (text_x - 14, 341, img.width - text_x + 14, 379), 12, hud.SHELL, hud.EDGE)
    draw_text(draw, (text_x, 344), label, 22, hud.WHITE, bold=True)
    if progress > 0:
        _plate(draw, (205, 3, 435, 15), 6, hud.CONTROL)
        _plate(draw, (205, 3, 205 + max(1, round(230 * min(1, progress))), 15), 6, border)
    return img


def render_spatial_status(message, progress=None):
    img = Image.new('RGBA', (460, 64))
    draw = ImageDraw.Draw(img)
    size = 26 if progress is None else 24
    label = fit(message, size, 420, True)
    tw = text_width(label, size, True)
    half_width = (tw if progress is None else max(120, tw)) / 2
    _plate(draw, (230 - half_width - 16, 6, 230 + half_width + 16, 58), 18, hud.SHELL, hud.EDGE)
    draw_text(draw, (230 - tw / 2, 13 if progress is None else 7), label, size,
              hud.WHITE, bold=True, stroke_width=1, stroke_fill=hud.STROKE)
    if progress is not None:
        start, end = 230 - half_width, 230 + half_width
        _plate(draw, (start, 44, end, 51), 4, hud.CONTROL)
        if progress > 0:
            _plate(draw, (start, 44, start + max(1, (end - start) * min(1, progress)), 51), 4, hud.MINT)
    return img


_SPATIAL_HIGHLIGHT = hud.MINT


def spatial_texture_size(width, height):
    resolution = 1920 / max(width, height)
    return max(64, round(width * resolution)), max(64, round(height * resolution))


def spatial_quad_metrics(points):
    edges = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
    top, right, bottom, left = edges
    return edges, min(1920, round(max(top, bottom))), min(1920, round(max(right, left)))


@lru_cache(maxsize=512)
def spatial_card_metrics(width, height, text, font_scale):
    inset = max(1, min(4, height // 14, width // 14))
    pad = inset + max(2, min(12, height // 10, width // 8))
    available_width, available_height = width - 2 * pad, height - 2 * pad
    text = text[:600]
    size = max(8, min(120, round(height * 0.63 * font_scale)))
    while size > 8:
        lines = wrap(text, size, available_width, bold=True)
        if len(lines) * line_height(size) <= available_height:
            break
        size -= max(1, size // 8)
    size = max(8, size)
    line_count = max(1, available_height // line_height(size))
    lines = wrap(text, size, available_width, bold=True, max_lines=line_count)
    return inset, pad, size, lines


def spatial_card_geometry(blocks, original, texture_size, font_scale):
    edges, heights, fonts = [], [], []
    for quad, source, translation in blocks:
        lengths, width, height = spatial_quad_metrics(np.asarray(quad) * texture_size)
        edges.append(lengths)
        heights.append(height)
        fonts.append(spatial_card_metrics(width, height, (source if original else translation)[:600], font_scale)[2])
    return spatial_reading.CardGeometry.from_cards([b[0] for b in blocks], texture_size, edges, heights, fonts)


def _spatial_text_card(width, height, text, opacity, font_scale, *, highlighted=False):
    card = Image.new('RGBA', (width, height))
    draw = ImageDraw.Draw(card)
    inset, pad, size, lines = spatial_card_metrics(width, height, text[:600], font_scale)
    background = hud.CARD if highlighted else hud.SHELL
    _plate(draw, (inset, inset, width - inset, height - inset), max(2, min(16, height // 4)),
           (*background[:3], round(opacity * 255)), hud.MINT if highlighted else hud.EDGE,
           4 if highlighted else 2)
    y = (height - len(lines) * line_height(size)) / 2
    for line in lines:
        x = pad if len(lines) > 1 else (width - text_width(line, size, True)) / 2
        draw_text(draw, (x, y), line, size, hud.WHITE, bold=True, stroke_width=1,
                  stroke_fill=hud.STROKE)
        y += line_height(size)
    return card


def render_spatial_bilingual_tooltip(original_text, translated_text, ui_lang='zh-CN') -> Image.Image:
    t = translator(ui_lang)
    pad, width = 28, 960
    sections = []
    height = 2 * pad + 12
    truncated = False
    for key, text, size, bold, accent in (
        ('spatial.translated', translated_text, 36, True, hud.MINT),
        ('spatial.original', original_text, 30, False, hud.SKY),
    ):
        lines = wrap(text or '—', size, width - 2 * pad, bold)
        if len(lines) > 3:
            truncated = True
            lines = lines[:3]
            last = lines[-1]
            while last and text_width(last + '…', size, bold) > width - 2 * pad:
                last = last[:-1]
            lines[-1] = last + '…'
        height += 30 + len(lines) * line_height(size)
        sections.append((t(key), lines, size, bold, accent))
    image = Image.new('RGBA', (width, height + 36 * truncated))
    draw = ImageDraw.Draw(image)
    _plate(draw, (0, 0, *image.size), 20, (*hud.SHELL[:3], 245), hud.MINT, 1.5)
    y = pad
    for label, lines, size, bold, accent in sections:
        if not bold:
            draw.line((pad, y + 4, width - pad, y + 4), fill=hud.EDGE)
            y += 12
        draw_text(draw, (pad, y), label, 20, accent, True)
        y += 30
        for line in lines:
            draw_text(draw, (pad, y), line, size, hud.WHITE, bold)
            y += line_height(size)
    if truncated:
        draw_text(draw, (pad, y + 8), t('spatial.readerOpenHint'), 22, hud.MINT)
    return image


@dataclass(frozen=True)
class ReaderLine:
    block: int
    y: int
    text: str
    size: int
    bold: bool
    heading: bool


def layout_spatial_reader(blocks, boxed_count=None, show_original=False, ui_lang='zh-CN'):
    t = translator(ui_lang)
    pages = [[]]
    top, bottom = 108, 710
    y = top
    for index in spatial_reading.reading_order(blocks, boxed_count):
        _, source, translation = blocks[index]
        sections = [('spatial.translated', translation, 38, True)]
        if show_original:
            sections.append(('spatial.original', source, 30, False))
        for key, text, size, bold in sections:
            step = line_height(size)
            if y + 34 + step > bottom:
                pages.append([])
                y = top
            pages[-1].append(ReaderLine(index, y, f'{index + 1} · {t(key)}', 22, True, True))
            y += 34
            for line in wrap(text or '—', size, 1280 - 2 * 56, bold):
                if y + step > bottom:
                    pages.append([])
                    y = top
                pages[-1].append(ReaderLine(index, y, line, size, bold, False))
                y += step
            y += 12
        y += 12
    return tuple(tuple(page) for page in pages)


def render_spatial_reader_page(pages, page=0, ui_lang='zh-CN'):
    t = translator(ui_lang)
    image = Image.new('RGBA', (1280, 800))
    draw = ImageDraw.Draw(image)
    _plate(draw, (0, 0, 1279, 799), 24, hud.SHELL, hud.MINT, 2)
    draw_text(draw, (56, 24), t('spatial.readerTitle'), 40, hud.WHITE, True)
    draw.line((56, 88, 1224, 88), fill=hud.EDGE, width=2)
    for line in pages[page]:
        draw_text(draw, (56, line.y), line.text, line.size, hud.MINT if line.heading else hud.WHITE, line.bold)
    draw.line((56, 728, 1224, 728), fill=hud.EDGE, width=2)
    draw_text(draw, (56, 744), t('spatial.readerControls'), 22, hud.SKY)
    label = t('spatial.readerPage', page=page + 1, total=len(pages))
    draw_text(draw, (1224 - text_width(label, 24, True), 742), label, 24, hud.WHITE, True)
    return image


def _composite_quad(image, points, text, opacity, font_scale, *, highlighted=False):
    _, cw, ch = spatial_quad_metrics(points)
    if cw < 8 or ch < 8:
        return
    start = np.maximum(0, np.floor(points.min(axis=0)).astype(int))
    end = np.minimum(image.size, np.ceil(points.max(axis=0)).astype(int))
    if np.any(end <= start):
        return
    # Pillow samples the card through the inverse homography of the projected quad.
    equations, values = [], []
    for (x, y), (u, v) in zip(points - start, ((0, 0), (cw, 0), (cw, ch), (0, ch))):
        equations.extend(((x, y, 1, 0, 0, 0, -u*x, -u*y), (0, 0, 0, x, y, 1, -v*x, -v*y)))
        values.extend((u, v))
    try:
        transform = np.linalg.solve(equations, values)
    except np.linalg.LinAlgError:
        return
    card = _spatial_text_card(cw, ch, text, opacity, font_scale, highlighted=highlighted)
    patch = card.transform(tuple(end - start), Image.Transform.PERSPECTIVE, tuple(transform),
                           resample=Image.Resampling.BICUBIC)
    image.alpha_composite(patch, tuple(start))


def _spatial_callout(image, points, text):
    draw = ImageDraw.Draw(image)
    margin, gap, pad = 6, 8, 12
    size = max(12, min(34, image.height // 10, image.width // 10))
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    max_width = image.width - 2 * margin
    max_width = min(max_width, max(200, round(image.width * 0.46)))
    text = text[:600]
    width = min(max_width, max(120, round(max(text_width(line, size, True) for line in text.split("\n")))
                               + 2 * pad))
    line_step = line_height(size)
    lines = wrap(text, size, width - 2 * pad, bold=True, max_lines=6)
    above = max(0, int(y0) - gap - margin)
    below = max(0, image.height - margin - gap - int(np.ceil(y1)))
    place_above = above >= len(lines) * line_step + 2 * pad or above > below
    space = above if place_above else below
    if space < line_step + 2 * pad:
        pad = 6
    max_lines = max(1, min(6, (space - 2 * pad) // line_step))
    lines = wrap(text, size, width - 2 * pad, bold=True, max_lines=max_lines)
    height = len(lines) * line_step + 2 * pad
    x = max(margin, min(image.width - margin - width, round((x0 + x1 - width) / 2)))
    y = int(y0) - gap - height if place_above else int(np.ceil(y1)) + gap
    y = max(margin, min(image.height - margin - height, y))
    _plate(draw, (x, y, x + width, y + height), 12, hud.SHELL, _SPATIAL_HIGHLIGHT, 3)
    for i, line in enumerate(lines):
        draw_text(draw, (x + pad, y + pad + i * line_step), line, size, hud.WHITE, bold=True)


def render_spatial_result(width, height, blocks, opacity, font_scale, *, hover_index=None, callout_text=None,
                          badges=()):
    size = spatial_texture_size(width, height)
    image = Image.new('RGBA', size)
    hovered = None
    for index, (quad, text) in enumerate(blocks):
        if text:
            points = np.asarray(quad) * size
            if index == hover_index:
                hovered = points, text
            else:
                _composite_quad(image, points, text, opacity, font_scale)
    if hovered is not None:
        points, text = hovered
        _composite_quad(image, points, text, opacity, font_scale, highlighted=True)
        if callout_text:
            _spatial_callout(image, points, callout_text)
    draw = ImageDraw.Draw(image)
    for badge in badges:
        selected = hover_index in badge.members
        member = hover_index if selected else badge.members[0]
        quad = np.asarray(blocks[member][0]) * size
        if selected:
            draw.line([tuple(p) for p in quad[[0, 1, 2, 3, 0]]], fill=hud.MINT, width=3)
        center = quad.mean(axis=0)
        if np.any(abs(center - (badge.x, badge.y)) > (badge.rx, badge.ry)):
            draw.line([tuple(center), (badge.x, badge.y)], fill=hud.MINT if selected else hud.EDGE, width=2)
    for badge in badges:
        x, y, rx, ry = badge.x, badge.y, badge.rx, badge.ry
        selected = hover_index in badge.members
        draw.ellipse((x-rx, y-ry, x+rx, y+ry), fill=hud.SHELL, outline=hud.MINT, width=3 if selected else 2)
        if len(badge.members) > 1:
            label = str(len(badge.members))
            font = max(8, min(40, ry, int(2.3 * rx / len(label))))
            _center_text(draw, (x-rx, y-ry, x+rx, y+ry), label, font, hud.WHITE, True)
        else:
            dot = max(1, min(rx, ry) // 4)
            draw.ellipse((x-dot, y-dot, x+dot, y+dot), fill=hud.WHITE)
    return image
