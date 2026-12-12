"""Standing-space subtitles, settings and controller-ray interaction."""

from dataclasses import dataclass
import math

import numpy as np

from . import render
from .spatial_capture import CapturePlane, ray_hit
from .spatial_input import HANDS
from .spatial_overlay import OverlaySurface


def axis_rotation(axis: str, degrees: float) -> np.ndarray:
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 'y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


@dataclass(frozen=True)
class Press:
    side: str
    button: str
    action: tuple


class UnifiedOverlay:
    def __init__(self, settings, overlay, upload, wrist_transform, dispatch, *, prefix, hover_texture):
        self.settings = settings
        self.content = OverlaySurface(overlay, prefix + '.unified', 24, upload)
        self.cursor = OverlaySurface(overlay, prefix + '.cursor', 25, upload)
        self.wrist_transform = wrist_transform
        self.dispatch = dispatch
        self.hover_texture = hover_texture
        self.mount = None
        self.space_base = None
        self._standing_from_raw = None
        self._head_at_anchor = None
        self._head_y_offset = 0.0
        self._space_local = None
        self.collapsed: bool = not settings.get('overlay_visible')
        self.settings_open: bool = False
        self.settings_tab: str = 'translate'
        self.settings_menu = None
        self.adjust_group: int = 0
        self.anchor_plane = self.plane = None
        self.alpha = 0.0
        self._shown_alpha = None
        self._view_key = None
        self._view = None
        self._own_signature = self._upper_scroll = None
        self.pages = {'upper': 0, 'self': 0}
        self._press = self._drag = None
        self._previous = dict.fromkeys(HANDS, (None, None))
        self._pointer = None

    @property
    def held_side(self):
        return self._press.side if self._press else self._drag[0] if self._drag else None

    def cancel(self):
        self._press = self._drag = self._pointer = None
        self._previous = dict.fromkeys(HANDS, (None, None))

    def reset_space(self):
        self.space_base = None
        self._standing_from_raw = None
        self._head_at_anchor = None
        self._head_y_offset = 0.0
        self._space_local = None
        self.cancel()

    def reset_position(self):
        self.hide_and_cancel()
        self.reset_space()
        self.settings_open = False
        self.settings_menu = None
        self.adjust_group = 0
        self.set_collapsed(False)
        # Submit a fresh transform even if the head has returned to the previous pose.
        self.content._transform = None

    def hide(self):
        self.content.hide()
        self.cursor.hide()

    def set_collapsed(self, collapsed):
        if collapsed == self.collapsed:
            return
        self.collapsed = collapsed
        self.cancel()
        self.cursor.hide()
        if self.plane is not None:
            self.plane = self._interaction_plane()

    def hide_and_cancel(self):
        self.anchor_plane = self.plane = None
        self.cancel()
        self.hide()

    def _update_space_anchor(self, sample):
        head = sample.head[:, 3]
        current = sample.standing_from_raw
        previous = self._standing_from_raw
        if self.space_base is None:
            self.space_base = sample.head.copy()
            self.space_base[:3, 3] += sample.head[:3, :3] @ (0.0, -0.20, -1.05)
        elif current is not None and previous is not None and not np.array_equal(current, previous):
            delta = current @ np.linalg.inv(previous)
            self.space_base = delta @ self.space_base
            if self._head_at_anchor is not None:
                # Keep a change of tracking origin out of the head-motion filter.
                self._head_at_anchor = delta @ self._head_at_anchor
        if current is not None:
            self._standing_from_raw = current.copy()

        if not self.settings.get('space_follow_head_y'):
            self._head_at_anchor = None
            self._head_y_offset = 0.0
        elif self._drag or self._head_at_anchor is None:
            self._head_at_anchor = head.copy()
            self._head_y_offset = 0.0
        else:
            target = head[1] - self._head_at_anchor[1]
            step = (target - self._head_y_offset) * 0.25
            self.space_base[1, 3] += step
            self._head_y_offset += step

    def _interaction_plane(self):
        base = self.anchor_plane
        if not self.collapsed:
            return base
        x0, y0, x1, y1 = render.UNIFIED_BUTTONS['hide']
        u = (x0 + x1) / (2 * render.UNIFIED_SIZE[0])
        v = (y0 + y1) / (2 * render.UNIFIED_SIZE[1])
        world = base.transform.copy()
        world[:3, 3] = base.local_to_world((u, v))
        minimum, maximum = (0.15, 0.24) if self.mount == 'space' else (0.068, 0.11)
        width = min(maximum, max(minimum, base.width * 0.28))
        return CapturePlane(world, width, width * render.UNIFIED_RESTORE_SIZE[1] / render.UNIFIED_RESTORE_SIZE[0])

    def _hit_plane(self):
        plane = self.plane
        if plane is not None and self.collapsed:
            return CapturePlane(plane.transform, plane.width * 1.45, plane.height * 2.0)
        return plane

    def prepare(self, sample, payload, *, visible, ui_lang, version, scroll, dashboard, capturing,
                keyboard_open=False, link_state=None):
        mount = self.settings.get('mount')
        if mount != self.mount:
            self.mount = mount
            self.adjust_group = 0
            self.alpha = 0.0
            self.cancel()
        self.anchor_plane = self.plane = None
        if (dashboard or sample.head is None or not visible
                or (not self.collapsed and not self.settings.get('overlay_visible'))):
            self.hide_and_cancel()
            return
        alpha = self.settings.get('wrist_alpha')
        space_locked = self.settings.get('space_locked')
        if mount == 'space':
            if space_locked:
                self._drag = None
            self._update_space_anchor(sample)
            local = np.eye(4)
            local[:3, 3] = [self.settings.get(key) for key in ('space_x', 'space_y', 'space_z')]
            local[:3, :3] = (axis_rotation('y', self.settings.get('space_yaw'))
                            @ axis_rotation('x', self.settings.get('space_pitch'))
                            @ axis_rotation('z', self.settings.get('space_roll')))
            self._space_local = local
            world, width = self.space_base @ local, self.settings.get('space_width')
        else:
            side = mount.removesuffix('_wrist')
            tracked = sample.wrists.get(side)
            if tracked is None:
                self.alpha = 0.0
                self.cancel()
                self.hide()
                return
            world, width = tracked @ self.wrist_transform(side, self.settings), self.settings.get('wrist_width')
            if self.settings.get('gaze_only'):
                to_head = sample.head[:3, 3] - world[:3, 3]
                distance = float(np.linalg.norm(to_head)) or 1.0
                facing = float(np.dot(world[:3, 2], to_head / distance))
                alpha *= min(1.0, max(0.0, (facing - 0.45) / 0.25)) if distance < 0.9 else 0.0
        self.anchor_plane = CapturePlane(world, width, width * render.UNIFIED_SIZE[1] / render.UNIFIED_SIZE[0])
        self.alpha += (alpha - self.alpha) * 0.35
        if abs(self.alpha - alpha) < 0.02:
            self.alpha = alpha
        if capturing or not self.alpha:
            self.cancel()
            self.hide()
            return
        self.plane = self._interaction_plane()
        own = payload.get('self') or {}
        own_signature = (own.get('pending_id'), own.get('pending_revision'), own.get('pending'),
                         own.get('dictation_status'), own.get('dictation_preview'),
                         *(own.get(field) for field in render.SELF_TRANSLATION_FIELDS))
        if own_signature != self._own_signature:
            self._own_signature = own_signature
            self.pages['self'] = 0
        if scroll != self._upper_scroll:
            self._upper_scroll = scroll
            self.pages['upper'] = 0
        scale = self.settings.get('wrist_font_scale')
        bg_alpha = self.settings.get('panel_bg_alpha')
        link_state = link_state or {}
        toggles = payload.get('toggles') or {}
        connected = link_state.get('connected', bool(payload) and not self.settings_open)
        header_key = (self.settings.get('header_toggles_locked'), connected,
                      tuple(sorted(link_state.get('busy') or ())), self.settings.get('spatial_enabled'),
                      tuple(toggles.get(lane, True) for lane in ('self', 'others', 'screenshot')))
        key = (version, ui_lang, scale, scroll, *self.pages.values(), mount, space_locked, bg_alpha,
               keyboard_open, self.settings_open, self.settings_tab, self.settings_menu, self.adjust_group,
               self.settings.version, header_key, link_state.get('toast') if self.settings_open else None)
        if key != self._view_key:
            data = dict(payload, _upper_page=self.pages['upper'])
            self._view = render.unified_view(data, ui_lang, scale, scroll, self.pages['self'],
                                             mount=mount, space_locked=space_locked, bg_alpha=bg_alpha,
                                             keyboard_open=keyboard_open, settings_open=self.settings_open,
                                             settings_tab=self.settings_tab, settings_menu=self.settings_menu,
                                             adjust_group=self.adjust_group, settings_data=self.settings.data,
                                             link_state=link_state)
            self._view_key = key

    def hits(self, sample, near, spatial):
        hits = {}
        if self.plane is None or not self.content.visible or self._view is None:
            return hits
        width, height = render.UNIFIED_SIZE
        pitch = float(self.settings.get('ray_pitch_offset') or 0.0)
        hit_plane = self._hit_plane()
        for side in HANDS:
            hand = sample.hand(side)
            if side in near or hand.pose is None:
                continue
            hit = ray_hit(hit_plane, hand, front_only=not self.collapsed, pitch_deg=pitch)
            if hit is None:
                continue
            distance, uv = hit
            button, action = None, None
            if self.collapsed:
                scale = (hit_plane.width / self.plane.width, hit_plane.height / self.plane.height)
                uv = np.clip(0.5 + (uv - 0.5) * scale, 0.04, 0.96)
                button = 'restore'
                action = ('panel_collapsed', False) if hand.trigger is not None else None
            else:
                x, y = uv * (width, height)
                for x0, y0, x1, y1, key, candidate in self._view['hits']:
                    if x0 <= x < x1 and y0 <= y < y1:
                        button = key
                        action = candidate if hand.trigger is not None else None
                        break
            grip = (not self.collapsed and self.mount == 'space'
                    and not self.settings.get('space_locked') and hand.grip is not None)
            if distance <= spatial.get(side, float('inf')) + 1e-6:
                hits[side] = (distance, uv, button, action, grip)
        return hits

    def interact(self, sample, hits, *, blocked=False):
        self._pointer = None
        if self.plane is None or blocked:
            self.cancel()
            return False
        locked = self.settings.get('space_locked')
        if locked:
            self._drag = None
        press, drag = self._press, self._drag
        if press:
            hand = sample.hand(press.side)
            hit = hits.get(press.side)
            if hand.pose is None or hand.trigger is None:
                self.cancel()
                return True
            if not hand.trigger:
                self._press = None
                if hit and hit[2:4] == (press.button, press.action):
                    collapsed = self.collapsed
                    self.dispatch(press.action)
                    if self.plane is None or self.collapsed != collapsed:
                        return True
            self._pointer = hit
        elif drag:
            side, relative = drag
            hand = sample.hand(side)
            if hand.pose is None or hand.grip is None:
                self.cancel()
                return True
            if self._head_at_anchor is not None and sample.head is not None:
                self._head_at_anchor = sample.head[:, 3].copy()
                self._head_y_offset = 0.0
            if hand.grip:
                world = hand.pose @ relative
                self.space_base = world @ np.linalg.inv(self._space_local)
                self.anchor_plane = self.plane = CapturePlane(world, self.plane.width, self.plane.height)
            else:
                self._drag = None
        else:
            for side, hit in sorted(hits.items(), key=lambda pair: pair[1][0]):
                hand = sample.hand(side)
                trigger, grip = self._previous[side]
                if self._pointer is None:
                    self._pointer = hit
                if not locked and hit[4] and hand.grip and grip is False:
                    self._drag = (side, np.linalg.inv(hand.pose) @ self.plane.transform)
                    self._pointer = None
                    break
                if hit[3] and hand.trigger and trigger is False:
                    self._press = Press(side, hit[2], hit[3])
                    self._pointer = hit
                    break
        self._previous = {
            side: (sample.hand(side).trigger, sample.hand(side).grip)
            if sample.hand(side).pose is not None else (None, None) for side in HANDS
        }
        return bool(press or drag or self.held_side)

    def frame(self, *, capturing=False):
        if self.plane is None or capturing:
            self.hide()
            return False
        pointer = self._pointer
        hover = pointer[2] if pointer else None
        # Raw uploads can flash, but transparent controls still need a readable hover state.
        if self.collapsed:
            ui_lang = self._view['ui_lang']
            bg_alpha = self._view['bg_alpha']
            key = (True, ui_lang, bg_alpha, bool(hover))
            make_image = lambda: render.render_unified_restore_button(ui_lang, bool(hover), bg_alpha)
        else:
            transparent_subtitles = self._view['mode'] == 'subtitles' and self._view['bg_alpha'] < 0.85
            content_hover = hover if self.hover_texture() or transparent_subtitles else None
            key = (False, self._view_key, content_hover)
            make_image = lambda: render.render_unified(self._view, content_hover)
        if not self.content.show(self.plane, key, make_image):
            self.cursor.hide()
            return False
        if self.alpha != self._shown_alpha:
            self.content.set_alpha(self.alpha)
            self._shown_alpha = self.alpha
        if pointer is None:
            self.cursor.hide()
            return True
        transform = self.plane.transform.copy()
        transform[:3, 3] = self.plane.local_to_world(pointer[1]) + transform[:3, 2] * 0.0015
        size = self.anchor_plane.width * 0.039
        self.cursor.show(CapturePlane(transform, size, size), bool(hover), lambda: render.render_cursor_dot(bool(hover)))
        return True

    def close(self):
        try:
            self.cursor.close()
        finally:
            self.content.close()
