"""Standing-space virtual keyboard and bilateral controller input."""

from dataclasses import dataclass
import logging
import math

import numpy as np
import openvr

from . import keyboard_render as art
from .keyboard_ime import IMEAction, TrilingualIME
from .settings import LIMITS
from .spatial_capture import CapturePlane, ray_hit
from .spatial_input import HANDS
from .spatial_overlay import OverlaySurface
from .unified_overlay import axis_rotation

log = logging.getLogger(__name__)
ASPECT = art.KB_H / art.KB_W
POKE_CONTACT = 0.004
POKE_RETRACT = 0.018
POKE_COOLDOWN = 0.09
REPEAT_DELAY = 0.42
REPEAT_INTERVAL = 0.09
REPEAT_KEYS = {'backspace', 'cursor_left', 'cursor_right'}
PREVIEW_KEY = art.Key(art.PREVIEW_BOX, '', ('preview',))


@dataclass(frozen=True)
class Pointer:
    distance: float
    uv: np.ndarray
    key: str | None
    poke: bool = False


@dataclass
class KeyHand:
    trigger: bool | None = None
    grip: bool | None = None
    pressed: str | None = None
    repeat_at: float | None = None
    depth: float | None = None
    poke_latched: bool = False
    poke_key: str | None = None
    last_poke: float = -math.inf

    def release(self):
        self.pressed = self.repeat_at = None

    def reset_poke(self):
        self.depth = self.poke_key = None
        self.poke_latched = False


@dataclass
class Drag:
    side: str
    relative: np.ndarray
    width: float
    updated: float
    scale_origin: np.ndarray | None = None
    scale_forward: np.ndarray | None = None
    scale_start_width: float = 0.0


class KeyboardOverlay:
    def __init__(self, settings, overlay, upload, link, *, pulse, hover_texture, prefix='ganlan.vroverlay'):
        self.settings = settings
        self.link = link
        self.pulse = pulse
        self.hover_texture = hover_texture
        self.surface = OverlaySurface(overlay, prefix + '.keyboard', 26, upload)
        self.cursors = {
            side: OverlaySurface(overlay, f'{prefix}.keyboard.{side}', order, upload)
            for side, order in zip(HANDS, (27, 28))
        }
        self.ime = TrilingualIME(mode=settings.get('keyboard_lang'),
                                pinyin_correction=settings.get('keyboard_pinyin_correction'))
        self.open = False
        self.plane = None
        self._world = self._standing_from_raw = None
        self._drag = None
        self._hands = {side: KeyHand() for side in HANDS}
        self._pointers = {}
        self._section, self._notice, self._ui_lang = {}, None, 'zh-CN'
        self._view = self._view_key = None
        self._cursor: int | None = None
        self._last_pending_id = None
        self._cand_page = 0
        self._last_composing = ''

    @property
    def held_sides(self):
        sides = {side for side, state in self._hands.items() if state.pressed is not None}
        if self._drag is not None:
            sides.add(self._drag.side)
        return sides

    def toggle(self):
        self.set_open(not self.open)

    def set_open(self, opened):
        self.open = bool(opened)
        if not self.open:
            self.cancel()
            self.hide()
            self.plane = None

    def reset_pose(self):
        self.cancel()
        self.plane = self._world = self._standing_from_raw = None

    def _end_drag(self):
        drag, self._drag = self._drag, None
        if drag is not None:
            self.settings.set('keyboard_width', drag.width)

    def cancel(self):
        self._end_drag()
        self._pointers.clear()
        for side, state in self._hands.items():
            self._hands[side] = KeyHand(last_poke=state.last_poke)

    def hide(self):
        for surface in (self.surface, *self.cursors.values()):
            surface.hide()

    def _place(self, sample, unified, width):
        current = sample.standing_from_raw
        previous = self._standing_from_raw
        if self._world is None:
            anchor = unified.anchor_plane if unified is not None and unified.mount == 'space' else None
            tilt = axis_rotation('x', -20)
            if anchor is None:
                self._world = sample.head.copy()
                offset = (0.0, -0.34, -0.58)
            else:
                self._world = anchor.transform.copy()
                offset = (0.0, -(anchor.height + width * ASPECT * tilt[1, 1]) / 2 - 0.035, 0.06)
            self._world[:3, 3] += self._world[:3, :3] @ offset
            self._world[:3, :3] = self._world[:3, :3] @ tilt
        elif current is not None and previous is not None and not np.array_equal(current, previous):
            self._world = current @ np.linalg.inv(previous) @ self._world
        if current is not None:
            self._standing_from_raw = current.copy()
        self.plane = CapturePlane(self._world, width, width * ASPECT)

    def prepare(self, sample, payload, *, unified=None, visible=True, ui_lang='zh-CN',
                dashboard=False, capturing=False):
        if not self.open or not visible or dashboard or capturing or sample.head is None:
            self.plane = None
            self.cancel()
            self.hide()
            return
        if self.settings.get('keyboard_locked'):
            self._end_drag()
        width = self._drag.width if self._drag else self.settings.get('keyboard_width')
        self._place(sample, unified, width)
        self._section = payload.get('self') or {}
        draft = self._section.get('pending') or ''
        pending_id = self._section.get('pending_id')
        if pending_id != self._last_pending_id or not draft:
            self._cursor = None
            self.ime.clear_predictions()
        elif self._cursor is not None:
            self._cursor = min(self._cursor, len(draft))
        self._last_pending_id = pending_id
        self._notice = payload.get('_confirm_notice')
        self._ui_lang = ui_lang
        self._refresh_view()

    def _refresh_view(self):
        ime = self.ime
        get = self.settings.get
        locked, poke, alpha = get('keyboard_locked'), get('keyboard_poke_enabled'), get('panel_bg_alpha')
        correction = get('keyboard_pinyin_correction')
        if correction != ime.pinyin_correction:
            ime.set_pinyin_correction(correction)
            self._cand_page = 0
        composing = ime.composing_display
        if composing != self._last_composing:
            self._cand_page = 0
            self._last_composing = composing
        candidates = () if ime.symbol_page or ime.mode == 'en' else ime.all_candidates
        key = (self._ui_lang, locked, poke, alpha, correction, ime.mode, ime.symbol_page, ime.shift, ime.caps,
               ime.ja_katakana, composing, candidates, self._cursor,
               self._section.get('pending'), self._section.get('pending_http'), self._section.get('confirm_status'),
               self._section.get('dictation_status'), self._section.get('dictation_preview'), self._notice)
        key += (self._cand_page,)
        if key != self._view_key:
            self._view = art.keyboard_view(ime, self._section, self._ui_lang, locked=locked,
                                           poke_enabled=poke, bg_alpha=alpha, notice=self._notice,
                                           cursor_pos=self._cursor, candidate_page=self._cand_page,
                                           candidates=candidates)
            self._cand_page = self._view.candidate_page
            self._view_key = (*key[:-1], self._cand_page)

    @property
    def _pitch(self):
        return float(self.settings.get('ray_pitch_offset') or 0.0)

    def _tip_local(self, hand, pitch):
        theta = math.radians(pitch)
        tip = hand.pose[:3, 3] + hand.pose[:3, :3] @ (0.0, 0.045 * math.sin(theta), -0.045 * math.cos(theta))
        return self.plane.transform[:3, :3].T @ (tip - self.plane.transform[:3, 3])

    def hits(self, sample, near=()):
        hits = {}
        if self.plane is None or not self.surface.visible:
            return hits
        pitch = self._pitch
        poke = self._drag is None and self.settings.get('keyboard_poke_enabled')
        for side in HANDS:
            hand = sample.hand(side)
            if side in near or hand.pose is None:
                continue
            if poke:
                x, y, z = self._tip_local(hand, pitch)
                uv = np.array((0.5 + x / self.plane.width, 0.5 - y / self.plane.height))
                if -0.045 <= z <= 0.085 and np.all((0 <= uv) & (uv <= 1)):
                    hits[side] = Pointer(abs(z), uv, self._view.key_at(uv), poke=True)
                    continue
            hit = ray_hit(self.plane, hand, front_only=True, pitch_deg=pitch)
            if hit is not None:
                distance, uv = hit
                hits[side] = Pointer(distance, uv, self._view.key_at(uv))
        return hits

    def _move_drag(self, hand, now, head=None):
        drag = self._drag
        if hand.pose is None or not hand.grip or self.settings.get('keyboard_locked'):
            self._end_drag()
            return
        dt = max(0.0, now - drag.updated)
        drag.updated = now
        if hand.trigger:
            position = hand.pose[:3, 3]
            if drag.scale_origin is None:
                forward = -hand.pose[:3, 2]
                if head is not None:
                    horizontal = -head[:3, 2].copy()
                    horizontal[1] = 0.0
                    if np.linalg.norm(horizontal) > 1e-6:
                        forward = horizontal
                drag.scale_origin = position.copy()
                drag.scale_forward = forward / np.linalg.norm(forward)
                drag.scale_start_width = drag.width
            lo, hi = LIMITS['keyboard_width']
            delta = (position - drag.scale_origin) @ drag.scale_forward
            drag.width = min(hi, max(lo, drag.scale_start_width + delta * 1.4))
        else:
            if drag.scale_origin is not None:
                drag.relative = np.linalg.inv(hand.pose) @ self._world
                drag.scale_origin = None
            elif abs(hand.stick[1]) >= 0.20:
                distance = -drag.relative[2, 3] + hand.stick[1] * dt * 0.75
                drag.relative[2, 3] = -min(2.50, max(0.15, distance))
            self._world = hand.pose @ drag.relative
        self.plane = CapturePlane(self._world, drag.width, drag.width * ASPECT)

    def _update_poke(self, state, hand, pointer, now):
        if not self.settings.get('keyboard_poke_enabled') or self._drag is not None or hand.pose is None:
            state.reset_poke()
            return False
        previous = state.depth
        state.depth = depth = self._tip_local(hand, self._pitch)[2]
        if depth >= POKE_RETRACT:
            state.poke_latched = False
            state.poke_key = None
        if (pointer and pointer.poke and pointer.key and not state.poke_latched
                and previous is not None and previous > POKE_CONTACT >= depth):
            state.poke_latched = True
            return now >= state.last_poke + POKE_COOLDOWN
        return False

    def interact(self, sample, hits, now, *, blocked=False):
        self._pointers = {}
        if self.plane is None or blocked:
            self.cancel()
            return
        if self._drag:
            drag_side = self._drag.side
            self._move_drag(sample.hand(drag_side), now, sample.head)
            hits = self.hits(sample, set(HANDS) - (hits.keys() - {drag_side}))
        if self._drag is None and not self.settings.get('keyboard_locked'):
            for side in sorted(hits, key=lambda hand: hits[hand].distance):
                hand, state = sample.hand(side), self._hands[side]
                if hand.grip and state.grip is False:
                    self._drag = Drag(side, np.linalg.inv(hand.pose) @ self.plane.transform,
                                      self.plane.width, now)
                    if hand.trigger:
                        self._move_drag(hand, now, sample.head)
                    state.release()
                    break

        self._pointers = {side: pointer for side, pointer in hits.items()
                          if self._drag is None or side != self._drag.side}
        # Resolve the displayed actions before a key can change the layout for the other hand.
        keys = self._view.keys
        for side in HANDS:
            hand, state = sample.hand(side), self._hands[side]
            pointer = self._pointers.get(side)
            name = pointer.key if pointer else None
            key = PREVIEW_KEY if name == 'preview' else keys.get(name)
            poke = self._update_poke(state, hand, pointer, now)
            if hand.pose is None or not hand.trigger:
                state.release()
            if key and hand.trigger and state.trigger is False:
                if self._activate(side, key, pointer):
                    state.pressed = name
                    state.repeat_at = now + REPEAT_DELAY if name in REPEAT_KEYS else None
            elif poke and key and self._activate(side, key, pointer):
                state.poke_key, state.last_poke = name, now
            elif state.repeat_at is not None:
                if key is None or name != state.pressed:
                    state.repeat_at = None
                elif now >= state.repeat_at and self._activate(side, key, pointer):
                    missed = math.floor((now - state.repeat_at) / REPEAT_INTERVAL)
                    state.repeat_at += (missed + 1) * REPEAT_INTERVAL
            if not self.open:
                return
            state.trigger, state.grip = (hand.trigger, hand.grip) if hand.pose is not None else (None, None)

    def _activate(self, side, key, pointer=None):
        if key.action is None:
            return False
        kind, *args = key.action
        if kind == 'candidate_global':
            index, expected = args
            action = self.ime.select_candidate_index(index, expected_text=expected)
            if not action.commit_text:
                return False
            self._cand_page = 0
        self.pulse(side, light=True)
        mode = self.ime.mode
        if kind == 'close':
            self.set_open(False)
        elif kind == 'lock':
            locked = not self.settings.get('keyboard_locked')
            self.settings.set('keyboard_locked', locked)
            if locked:
                self._end_drag()
        elif kind == 'poke':
            self.settings.set('keyboard_poke_enabled', not self.settings.get('keyboard_poke_enabled'))
            for state in self._hands.values():
                state.reset_poke()
        elif kind == 'correction':
            enabled = not self.settings.get('keyboard_pinyin_correction')
            self.settings.set('keyboard_pinyin_correction', enabled)
            self.ime.set_pinyin_correction(enabled)
            self._cand_page = 0
        elif kind == 'mode':
            self.ime.set_mode(args[0])
        elif kind == 'cycle_mode':
            self.ime.cycle_mode()
        elif kind == 'symbols':
            self.ime.toggle_symbols()
        elif kind == 'kana':
            self.ime.toggle_ja_kana()
        elif kind == 'page':
            self._cand_page = max(0, min(self._cand_page + args[0], self._view.candidate_page_count - 1))
        elif kind == 'preview' and pointer is not None:
            self._cursor = art.preview_cursor_at_x(self._view, pointer.uv[0] * art.KB_W)
            self.ime.clear_composition()
        elif kind == 'cursor':
            self.ime.clear_composition()
            end = len(self._section.get('pending') or '')
            cursor = end if self._cursor is None else self._cursor
            self._cursor = max(0, min(end, cursor + args[0]))
        elif kind == 'caps':
            self.ime.caps = not self.ime.caps
            self.ime.shift = False
        elif kind == 'dictation':
            self.link.self_dictation('toggle')
        elif kind == 'candidate_global':
            self._apply_draft_action(action)
        elif kind == 'input':
            self._apply_draft_action(self._keyboard_input(args[0]))
        if self.ime.mode != mode:
            self.settings.set('keyboard_lang', self.ime.mode)
        return True

    def _keyboard_input(self, key):
        ime = self.ime
        composing = not ime.shift and not ime.symbol_page and ime.mode in ('zh', 'ja') and ime.composing_display
        if composing and len(key) == 1:
            if key in '1234567890':
                candidate = self._view.keys.get(f'candidate_{int(key) - 1}')
                if candidate:
                    _, index, expected = candidate.action
                    return ime.select_candidate_index(index, expected_text=expected)
                return IMEAction()
            if key in '-=' and self._view.candidate_page_count > 1:
                offset = -1 if key == '-' else 1
                self._cand_page = max(0, min(self._cand_page + offset, self._view.candidate_page_count - 1))
                return IMEAction()
        return ime.input_key(key)

    def _apply_draft_action(self, action):
        if action.commit_text:
            if self._cursor is None:
                self.link.self_confirm_edit('append', text=action.commit_text)
            else:
                self.link.self_confirm_edit('insert', text=action.commit_text, cursor=self._cursor)
                self._cursor += len(action.commit_text)
        if action.backspace_draft:
            if self._cursor is None:
                self.link.self_confirm_edit('backspace', count=action.backspace_draft)
            elif self._cursor > 0:
                self.link.self_confirm_edit('backspace', count=action.backspace_draft, cursor=self._cursor)
                self._cursor = max(0, self._cursor - action.backspace_draft)
        for name in ('clear', 'undo', 'confirm'):
            if getattr(action, name + '_draft'):
                self._cursor = None
                self.link.self_confirm_keyboard_action(name)

    def frame(self, *, capturing=False):
        if self.plane is None or capturing:
            self.hide()
            return
        self._refresh_view()
        hover = tuple((side, pointer.key) for side, pointer in self._pointers.items() if pointer.key)
        pressed = tuple((side, key) for side, key in hover
                        if key in (self._hands[side].pressed, self._hands[side].poke_key))
        feedback = (hover, pressed) if self.hover_texture() or self._view.bg_alpha < 0.85 else ((), ())
        if not self.surface.show(self.plane, (self._view_key, feedback),
                                 lambda: art.render_keyboard(self._view, *feedback)):
            for cursor in self.cursors.values():
                cursor.hide()
            return
        for side, cursor in self.cursors.items():
            pointer = self._pointers.get(side)
            if pointer is None:
                cursor.hide()
                continue
            transform = self.plane.transform.copy()
            transform[:3, 3] = self.plane.local_to_world(pointer.uv) + transform[:3, 2] * 0.002
            size = self.plane.width * (0.044 if pointer.poke else 0.034)
            style = (pointer.poke, bool(pointer.key), (side, pointer.key) in pressed)
            cursor.show(CapturePlane(transform, size, size), style,
                        lambda: art.cursor_image(side, poke=style[0], hover=style[1], pressed=style[2]))

    def close(self):
        try:
            self.cancel()
        finally:
            for surface in (*self.cursors.values(), self.surface):
                try:
                    surface.close()
                except openvr.OpenVRError:
                    log.warning('Could not destroy %s', surface.key, exc_info=True)
