"""Offline Stage C rendering, controller input, and world integration tests."""

from dataclasses import replace
from itertools import combinations
import json
from threading import Event, Thread
from unittest.mock import Mock, call

import numpy as np
import openvr
import pytest

from test_vr_spatial import Harness, make_unified, panel_ray, pose, prepare_unified, unified_payload
from shared.draft_edit import edit_source
from vr_overlay import keyboard_render as art, render
from vr_overlay.keyboard_ime import TrilingualIME, _Candidate
from vr_overlay.keyboard_overlay import KeyboardOverlay
from vr_overlay.link import MainLink
from vr_overlay.main import OverlayApp, wrist_transform
from vr_overlay.settings import LIMITS, Settings
from vr_overlay.spatial_capture import CapturePlane
from vr_overlay.spatial_input import HANDS, HandInput, InputFrame, SteamVRInput
from vr_overlay.spatial_overlay import ReaderState, SpatialResult
from vr_overlay.strings import STRINGS
from vr_overlay.unified_overlay import UnifiedOverlay, axis_rotation


@pytest.fixture(autouse=True)
def isolated_user_lexicon(monkeypatch, tmp_path):
    monkeypatch.setenv('GANLAN_PERSISTENT_DATA_DIR', str(tmp_path))


def overlaps(a, b):
    return max(a[0], b[0]) <= min(a[2], b[2]) and max(a[1], b[1]) <= min(a[3], b[3])


def center(box, size=art.KB_SIZE):
    x0, y0, x1, y1 = box
    return (x0 + x1) / (2 * size[0]), (y0 + y1) / (2 * size[1])


def aim(keyboard, key, *, trigger=False, grip=False, stick=0, tip_depth=None, x=None):
    plane = keyboard.plane
    box = art.PREVIEW_BOX if key == 'preview' else keyboard._view.keys[key].box
    u, v = center(box)
    target = plane.local_to_world((u if x is None else x / art.KB_W, v))
    hand = plane.transform.copy()
    distance = 0.33 if tip_depth is None else tip_depth + 0.045
    hand[:3, 3] = target + hand[:3, 2] * distance
    hand[:3, :3] = hand[:3, :3] @ axis_rotation('x', -keyboard.settings.get('ray_pitch_offset'))
    return HandInput(hand, trigger, grip, (0.0, stick))


class KeyboardRig:
    def __init__(self, settings, overlay=None, link=None):
        self.settings = settings
        self.overlay = overlay if overlay is not None else Mock(createOverlay=Mock(side_effect=lambda key, _: key))
        self.upload, self.pulse = Mock(return_value=True), Mock()
        self.link = link if link is not None else Mock()
        self.keyboard = KeyboardOverlay(settings, self.overlay, self.upload, self.link, prefix='test',
                                        pulse=self.pulse, hover_texture=lambda: True)
        self.keyboard.set_open(True)
        self.payload = {}

    def step(self, now, *, dashboard=False, **hands):
        k = self.keyboard
        frame = InputFrame(pose(), hands)
        k.prepare(frame, self.payload, dashboard=dashboard)
        k.interact(frame, k.hits(frame), now)
        k.frame()

    def tap(self, name, now, side='left', *, x=None):
        hand = aim(self.keyboard, name, x=x)
        for offset, trigger in ((0, False), (0.01, True), (0.02, False)):
            self.step(now + offset, **{side: replace(hand, trigger=trigger)})


@pytest.fixture
def rig(tmp_path):
    settings = Settings(tmp_path / 'settings.json')
    settings.set('keyboard_lang', 'en')
    instance = KeyboardRig(settings)
    instance.step(0)
    yield instance
    instance.keyboard.close()


@pytest.mark.parametrize('lang', STRINGS)
@pytest.mark.parametrize('mode', ['en', 'zh', 'ja'])
@pytest.mark.parametrize('symbols', [False, True])
def test_keyboard_layout_localization_and_rgba(lang, mode, symbols):
    ime = TrilingualIME(mode)
    if symbols:
        ime.toggle_symbols()
    elif mode in ('ja', 'zh'):
        for letter in 'ni' if mode == 'zh' else 'kan':
            ime.input_key(letter)
    t = STRINGS[lang]
    for alpha in (0.85, 0.0):
        view = art.keyboard_view(ime, {'pending': 'Old draft ' * 25 + 'TAIL', 'confirm_status': 'sending'},
                                 lang, locked=False, poke_enabled=True, bg_alpha=alpha)
        boxes = [art.PREVIEW_BOX, *(key.box for key in view.keys.values())]
        if view.hint:
            boxes.append(art.HINT_BOX)
        assert not any(overlaps(a, b) for a, b in combinations(boxes, 2))
        assert view.status == t['kb.sending']
        assert view.keys['confirm'].label == t['kb.send']
        assert (view.keys['enter'].label, view.keys['enter'].action) == ('Enter', ('input', 'enter'))
        for name in ('confirm', 'dictation', 'enter'):
            key = view.keys[name]
            assert render.text_width(key.label, key.size, True) <= key.box[2] - key.box[0] - 14
        assert view.keys['close'].label == t['kb.close']
        assert view.keys['correction'].label == t['kb.corr.on']
        assert view.keys['poke'].label == t['kb.poke.on']
        assert view.keys['lock'].label == t['kb.lock']
        assert view.keys['mode_' + mode].active
        assert view.keys['symbols'].label == t['kb.abc' if symbols else 'kb.symbols']
        for name, key in view.keys.items():
            assert view.key_at(center(key.box)) == (name if key.action else None)
        if symbols:
            assert {'1', '0', '「', '」', '！', '？', '…', '、', '。'} <= view.keys.keys()
        elif mode != 'en':
            assert view.keys['candidate_0'].label.startswith('1 ')
            assert view.keys[','].label == ('，' if mode == 'zh' else '、')
            assert ('kana' in view.keys) == (mode == 'ja')
        else:
            assert view.hint == t['kb.hint.resize']
        image = art.render_keyboard(view, (('left', 'space'), ('right', 'space')), (('right', 'space'),))
        assert image.mode == 'RGBA' and image.size == (1560, 680)
        assert image.getpixel((10, 280))[3] == round(255 * alpha)
        assert image.getpixel((view.keys['confirm'].box[2] - 20, view.keys['confirm'].box[1] + 12))[3] == 255
        x0, y0, x1, y1 = view.keys['backspace'].box
        assert image.getpixel(((x0 + x1) // 2, (y0 + y1) // 2 - 13)) == art.TEXT
        if not symbols:
            x0, y0, x1, y1 = view.keys['shift'].box
            assert image.getpixel(((x0 + x1) // 2, (y0 + y1) // 2 - 16)) == art.TEXT
        for index, side in enumerate(HANDS):
            x0, _, x1, y1 = view.keys['space'].box
            assert image.getpixel((x0 + (x1 - x0) * (index * 2 + 1) // 4, y1 - 5)) == (*art.HAND_COLORS[side], 255)
        if view.composing:
            assert art.hud.SKY in {color for _, color in image.crop(art.PREVIEW_BOX).getcolors(65536)}


@pytest.mark.parametrize('lang, label', [('zh-CN', '键盘'), ('en', 'Keyboard'),
                                        ('ja', 'キーボード'), ('ko', '키보드')])
def test_unified_keyboard_button_and_manual_draft_actions(lang, label):
    box = render.UNIFIED_BUTTONS['keyboard']
    assert box[3] - box[1] >= 48
    assert all(not overlaps(box, rect) for name, rect in render.UNIFIED_BUTTONS.items() if name != 'keyboard')
    assert render.text_width(label, 24, True) <= box[2] - box[0] - 12
    payload = unified_payload()
    payload.update(self_confirm_mode=False, self_confirm_supported=False)
    payload['self']['pending_manual'] = True
    view = render.unified_view(payload, lang, 1, 0, 0, bg_alpha=0, keyboard_open=True)
    assert view['button_boxes']['keyboard'] == box
    assert view['buttons']['keyboard'] == (label, ('keyboard_toggle',), True)
    assert all(view['buttons'][key][1][:2] == ('pending', key) for key in ('confirm', 'clear', 'undo'))
    assert render.render_unified(view).getpixel((box[0] + 13, box[1] + 9))[3] == 0
    assert render.render_unified(view, 'keyboard').getpixel((box[0] + 13, box[1] + 9))[3] == 217


def make_app(rig, spatial=None):
    app = OverlayApp.__new__(OverlayApp)
    app.settings, app.keyboard, app.link = rig.settings, rig.keyboard, rig.link
    app.link.vr_mode = True
    app.link.snapshot.return_value = unified_payload()
    app.link.current_toast.return_value = ''
    app.link.busy = set()
    app.inputs, app.spatial = Mock(), spatial
    app.others_history = []
    app.self_history, app._history_version = [], -1
    app.unified = UnifiedOverlay(app.settings, rig.overlay, rig.upload, wrist_transform, app.on_action,
                                 prefix='test', hover_texture=lambda: True)
    return app


def app_frame(app, frame, now, dashboard=False):
    app.inputs.poll.return_value = frame
    before = app.inputs.poll.call_count
    app._world_frame(dashboard, now)
    assert app.inputs.poll.call_count == before + 1


def test_world_toggle_anchor_reset_and_close(rig):
    rig.settings.set_many({'mount': 'space', 'ui_language': 'zh-CN'})
    app = make_app(rig)
    k = rig.keyboard
    k.set_open(False)
    k.reset_pose()
    blank = InputFrame(pose())
    try:
        app_frame(app, blank, 0)
        assert app.unified._view['buttons']['keyboard'] == ('键盘', ('keyboard_toggle',), False)
        for start, expected in ((0.1, True), (0.2, False)):
            for offset, trigger in ((0, False), (0.01, True), (0.02, False)):
                app_frame(app, panel_ray(app.unified, 'keyboard', trigger=trigger), start + offset)
            app_frame(app, blank, start + 0.04)
            assert k.open is k.surface.visible is expected
            assert app.unified._view['buttons']['keyboard'][2] is expected
            if expected:
                unified_plane = app.unified.plane
                relative = np.linalg.inv(unified_plane.transform) @ k.plane.transform
                np.testing.assert_allclose(relative[:3, :3], axis_rotation('x', -20), atol=1e-12)
                assert relative[2, 3] == pytest.approx(0.06)
                assert relative[1, 3] + k.plane.height * relative[1, 1] / 2 == pytest.approx(
                    -unified_plane.height / 2 - 0.035)
        app.on_action(('keyboard_toggle',))
        app.on_action(('keyboard_reset',))
        assert k.plane is None
        rig.settings.set('mount', 'left_wrist')
        app_frame(app, InputFrame(pose(x=0.4, y=1.3)), 0.4)
        np.testing.assert_allclose(k.plane.transform[:3, 3], (0.4, 0.96, -0.58))
        for offset, trigger in ((0, False), (0.01, True)):
            app_frame(app, InputFrame(pose(), {'right': aim(k, 'close', trigger=trigger)}), 0.5 + offset)
        assert not k.open and not k.surface.visible
    finally:
        app.unified.close()


def test_open_and_reset_keyboard_uses_full_panel_anchor_while_collapsed(rig):
    rig.settings.set('mount', 'space')
    app = make_app(rig)
    k = rig.keyboard
    k.set_open(False)
    k.reset_pose()
    try:
        app.on_action(('panel_collapsed', True))
        app.on_action(('keyboard_toggle',))
        frame = InputFrame(pose())
        app_frame(app, frame, 0.0)
        anchor = app.unified.anchor_plane
        assert app.unified.plane is not anchor
        relative = np.linalg.inv(anchor.transform) @ k.plane.transform
        np.testing.assert_allclose(relative[:3, :3], axis_rotation('x', -20), atol=1e-12)
        assert relative[0, 3] == pytest.approx(0)
        assert relative[1, 3] + k.plane.height * relative[1, 1] / 2 == pytest.approx(-anchor.height / 2 - 0.035)
        assert relative[2, 3] == pytest.approx(0.06)

        rig.settings.set('space_x', 0.14)
        app.on_action(('keyboard_reset',))
        app_frame(app, frame, 0.1)
        assert k.plane.transform[0, 3] == pytest.approx(app.unified.anchor_plane.transform[0, 3])
        assert k.plane.transform[0, 3] != pytest.approx(app.unified.plane.transform[0, 3])
    finally:
        app.unified.close()


def test_both_rays_type_on_press_and_all_three_surfaces_are_passive(rig):
    k = rig.keyboard
    hands = {side: aim(k, key) for side, key in zip(HANDS, ('a', 'k'))}
    rig.step(0.1, **hands)
    rig.step(0.2, left=replace(hands['left'], trigger=True), right=hands['right'])
    rig.step(0.3, **{side: replace(hand, trigger=True) for side, hand in hands.items()})
    assert k.held_sides == set(HANDS)
    assert all(cursor.visible for cursor in k.cursors.values())
    assert rig.pulse.call_args_list == [call('left', light=True), call('right', light=True)]
    assert rig.link.self_confirm_edit.call_args_list == [call('append', text='a'), call('append', text='k')]
    rig.step(0.4, **hands)
    assert not k.held_sides
    for surface, order in zip((k.surface, *k.cursors.values()), (26, 27, 28)):
        rig.overlay.setOverlaySortOrder.assert_any_call(surface.handle, order)
        rig.overlay.setOverlayInputMethod.assert_any_call(surface.handle, openvr.VROverlayInputMethod_None)
        rig.overlay.setOverlayFlag.assert_any_call(surface.handle,
                                                   openvr.VROverlayFlags_MakeOverlaysInteractiveIfVisible, False)
    assert rig.overlay.setOverlayInputMethod.call_count == rig.overlay.setOverlayFlag.call_count == 3
    rig.step(0.5, **{side: replace(hand, trigger=True) for side, hand in hands.items()})
    assert rig.link.self_confirm_edit.call_args_list[-2:] == [call('append', text='a'), call('append', text='k')]
    handles = [k.surface.handle, *(cursor.handle for cursor in k.cursors.values())]
    k.close()
    assert {c.args[0] for c in rig.overlay.destroyOverlay.call_args_list} == set(handles)


def test_light_haptic_keeps_default_and_double_patterns():
    inputs = SteamVRInput.__new__(SteamVRInput)
    inputs.haptics, inputs.sources, inputs.vr_input = {'right': 5}, {'right': 13}, Mock()
    inputs.pulse('right')
    inputs.pulse('right', light=True)
    inputs.pulse('right', double=True, light=True)
    assert inputs.vr_input.triggerHapticVibrationAction.call_args_list == [
        call(5, 0, 0.035, 110, 0.3, 13), call(5, 0, 0.018, 140, 0.28, 13),
        call(5, 0, 0.075, 130, 0.8, 13), call(5, 0.14, 0.075, 130, 0.8, 13),
    ]


def test_backspace_repeats_only_while_held_on_the_original_key(rig):
    hand = aim(rig.keyboard, 'backspace')
    down = replace(hand, trigger=True)
    for now, current, count in ((0.1, hand, 0), (1.0, down, 1), (1.419, down, 1),
                                (1.42, down, 2), (1.509, down, 2), (1.511, down, 3),
                                (1.6, hand, 3), (2.0, hand, 3), (2.1, down, 4),
                                (2.2, aim(rig.keyboard, 'a', trigger=True), 4), (3.0, down, 4)):
        rig.step(now, left=current)
        assert rig.link.self_confirm_edit.call_args_list == [call('backspace', count=1)] * count
    assert rig.pulse.call_args_list == [call('left', light=True)] * 4


def test_poke_crossing_retract_cooldown_rear_approach_and_toggle(rig):
    k = rig.keyboard
    for now, depth, count in (
        (0.10, -0.02, 0), (0.11, 0.002, 0), (0.12, -0.002, 0),
        (0.20, 0.031, 0), (0.21, 0.003, 1),
        (0.24, 0.013, 1), (0.25, 0.003, 1),
        (0.26, 0.022, 1), (0.27, 0.002, 1),
        (0.33, 0.009, 1), (0.34, -0.004, 1),
        (0.35, 0.019, 1), (0.36, 0.003, 2),
    ):
        rig.step(now, left=aim(k, 'a', tip_depth=depth))
        assert k.cursors['left'].visible and k._pointers['left'].poke
        assert rig.link.self_confirm_edit.call_args_list == [call('append', text='a')] * count
    assert rig.pulse.call_args_list == [call('left', light=True)] * 2
    rig.tap('poke', 0.42, 'right')
    assert not rig.settings.get('keyboard_poke_enabled')
    for now, depth in ((0.50, 0.03), (0.6, 0.001)):
        rig.step(now, left=aim(k, 'a', tip_depth=depth))
        assert not k._pointers['left'].poke
    assert rig.link.self_confirm_edit.call_count == 2
    rig.tap('a', 0.7)
    assert rig.link.self_confirm_edit.call_count == 3


def test_grip_trigger_scales_in_place_and_reanchors_on_release(rig):
    k = rig.keyboard
    original = k.plane.transform.copy()
    hand = aim(k, 'space')
    rig.step(0.05, left=hand)
    rig.step(0.10, left=replace(hand, grip=True))
    motion = pose(0.23, -0.16, 0.18, yaw=0.37)
    motion[:3, :3] = motion[:3, :3] @ axis_rotation('z', -29)
    moved = motion @ hand.pose
    rig.step(0.3, left=HandInput(moved, False, True))
    np.testing.assert_allclose(k.plane.transform, motion @ original, atol=1e-12)
    frozen = k.plane.transform.copy()
    assert k.plane.width == 0.68
    for now, z, width in ((0.4, 0, 0.68), (0.5, -0.2, 0.96), (0.6, -1, 1.20),
                          (0.7, 1, 0.30), (0.8, 0.1, 0.54)):
        scaling = moved.copy()
        scaling[:3, 3] += (z, z / 2, z)
        rig.step(now, left=HandInput(scaling, True, True, (0, 1)))
        np.testing.assert_array_equal(k.plane.transform, frozen)
        assert k.plane.width == pytest.approx(width)
    assert rig.settings.get('keyboard_width') == 0.68
    release = pose(-0.08, 0.02, 0.04, yaw=0.2) @ scaling
    rig.step(0.9, left=HandInput(release, False, True))
    np.testing.assert_allclose(k.plane.transform, frozen, atol=1e-12)
    assert k._drag.scale_origin is None
    resume = pose(0.04, -0.06, 0.11, yaw=-0.12)
    rig.step(1.0, left=HandInput(resume @ release, False, True))
    np.testing.assert_allclose(k.plane.transform, resume @ frozen, atol=1e-12)
    assert k.plane.height == pytest.approx(0.54 * art.KB_H / art.KB_W)
    rig.step(1.1, left=HandInput(resume @ release, False, False))
    assert not k.held_sides
    assert Settings(rig.settings.path).get('keyboard_width') == pytest.approx(0.54)
    rig.link.self_confirm_edit.assert_not_called()


def test_grip_stick_moves_along_hand_forward_without_scaling(rig):
    k = rig.keyboard
    hand = aim(k, 'space')
    rig.step(0.1, left=hand)
    rig.step(0.2, left=replace(hand, grip=True))
    relative = k._drag.relative.copy()
    start = -relative[2, 3]
    for now, y, distance in ((0.4, 0.19, start), (0.8, 1, start + 0.3),
                             (5.0, 1, 2.50), (10.0, -1, 0.15)):
        rig.step(now, left=replace(hand, grip=True, stick=(0, y)))
        relative[2, 3] = -distance
        np.testing.assert_allclose(k.plane.transform, hand.pose @ relative, atol=1e-12)
        assert k.plane.width == pytest.approx(0.68)
    rig.step(10.1, left=hand)
    assert Settings(rig.settings.path).get('keyboard_width') == 0.68


@pytest.mark.parametrize('reason', ('lock', 'dashboard', 'tracking_lost'))
def test_drag_cancellation_persists_and_locked_keyboard_still_types(rig, reason):
    k = rig.keyboard
    hand = aim(k, 'space')
    rig.step(0.1, left=hand)
    down = replace(hand, grip=True, trigger=True)
    rig.step(0.2, left=down)
    down = replace(down, pose=pose(z=-0.1) @ hand.pose)
    for now, depth in ((0.25, 0.035), (0.3, 0.001)):
        rig.step(now, left=down, right=aim(k, 'a', tip_depth=depth))
    rig.link.self_confirm_edit.assert_not_called()
    live = k.plane.width
    assert live == pytest.approx(0.82)
    if reason == 'lock':
        rig.settings.set('keyboard_locked', True)
        rig.step(0.4, left=down)
    elif reason == 'dashboard':
        rig.step(0.4, dashboard=True, left=down)
        assert not k.surface.visible
        rig.step(0.45)
    else:
        rig.step(0.4)
    assert not k.held_sides
    assert Settings(rig.settings.path).get('keyboard_width') == pytest.approx(live, abs=1e-4)
    if not rig.settings.get('keyboard_locked'):
        rig.tap('lock', 0.48)
    assert k._view.keys['lock'].active
    for now, grip in ((0.6, False), (0.7, True)):
        rig.step(now, left=aim(k, 'j', grip=grip, stick=1))
        assert not k.held_sides
    rig.tap('j', 0.8, 'left')
    for now, depth in ((1.0, 0.031), (1.1, 0.003)):
        rig.step(now, right=aim(k, 'k', tip_depth=depth))
    assert rig.link.self_confirm_edit.call_args_list == [call('append', text='j'), call('append', text='k')]


@pytest.mark.parametrize('value', ['false', 0, 1, None, []])
def test_keyboard_settings_validate_persisted_types(tmp_path, value):
    path = tmp_path / 'settings.json'
    path.write_text(json.dumps({'keyboard_locked': value, 'keyboard_poke_enabled': value,
                                'keyboard_lang': 'ko', 'keyboard_width': 50}), encoding='utf-8')
    settings = Settings(path)
    assert not settings.get('keyboard_locked') and settings.get('keyboard_poke_enabled') is True
    assert settings.get('keyboard_lang') == 'zh' and settings.get('keyboard_width') == LIMITS['keyboard_width'][1]
    settings.set_many({'keyboard_locked': True, 'keyboard_poke_enabled': False,
                       'keyboard_lang': 'ja', 'keyboard_width': -5})
    reloaded = Settings(path)
    assert reloaded.get('keyboard_locked') is True and reloaded.get('keyboard_poke_enabled') is False
    assert reloaded.get('keyboard_lang') == 'ja' and reloaded.get('keyboard_width') == 0.30


def test_standing_tracking_and_calibrated_downward_ray(rig):
    k = rig.keyboard
    frame = InputFrame(pose(), standing_from_raw=pose())
    k.prepare(frame, {})
    before = k.plane.transform.copy()
    assert before[1, 2] > 0
    standing = pose(0.16, 1.35, yaw=0.27)
    frame = InputFrame(standing @ pose(y=0.2), standing_from_raw=standing)
    k.prepare(frame, {})
    np.testing.assert_allclose(k.plane.transform, standing @ before)
    k.prepare(replace(frame, standing_from_raw=None), {})
    lowered = pose(y=-0.42)
    frame = InputFrame(lowered @ frame.head, standing_from_raw=lowered @ standing)
    k.prepare(frame, {})
    np.testing.assert_allclose(k.plane.transform, lowered @ standing @ before)

    hand = aim(k, 'q')
    rig.settings.set('ray_pitch_offset', 0)
    frame = replace(frame, hands={'right': hand})
    flat = k.hits(frame).get('right')
    assert flat is None or flat.key != 'q'
    rig.settings.set('ray_pitch_offset', -18)
    assert k.hits(frame)['right'].key == 'q'


def test_raw_upload_keeps_opaque_keyboard_texture_cached_while_aiming(rig):
    k = rig.keyboard
    k.hover_texture = lambda: False
    for label in ('a', 'k', 'j'):
        rig.step(0.1, left=aim(k, label))
    uploads = lambda: [c for c in rig.upload.call_args_list if c.args[0] == k.surface.handle]
    assert len(uploads()) == 1
    rig.settings.set('panel_bg_alpha', 0)
    for label in ('a', 'k', 'j', 'j'):
        rig.step(0.2, left=aim(k, label))
    assert len(uploads()) == 4


@pytest.mark.parametrize('reader', [False, True])
def test_d3d_fallback_invalidates_keyboard_and_spatial_surfaces(rig, tmp_path, reader):
    h = Harness(tmp_path)
    spatial = h.controller
    app = make_app(rig, spatial)
    app.overlay = rig.overlay
    app._uploaded, app._upload_retry_at, app._vr_textures = {}, {}, {}
    app._d3d = Mock()
    app._d3d.update.side_effect = RuntimeError('texture upload failed')
    k = rig.keyboard
    try:
        h.complete()
        spatial.result.detached = True
        x, y, _ = spatial.result.plane.local_to_world(spatial.result.blocks[0][0].mean(axis=0))
        spatial._pin_result()
        if reader:
            spatial._reader = ReaderState(spatial.pinned_results[0])
        h.step(1.0, left=(x, y, -0.4))
        h.step(1.17, left=(x, y, -0.4))
        rig.step(0.1, left=aim(k, 'a'), right=aim(k, 'k'))
        surfaces = (k.surface, *k.cursors.values(), spatial.cursor_surface, spatial.tooltip_surface,
                    spatial.pinned_surfaces[0])
        assert all(s._image_key is not None for s in surfaces)
        for surface in surfaces:
            ov = surface.overlay
            ov.setOverlayInputMethod.assert_any_call(surface.handle, openvr.VROverlayInputMethod_None)
            ov.setOverlayFlag.assert_any_call(surface.handle, openvr.VROverlayFlags_MakeOverlaysInteractiveIfVisible, False)
        assert app._upload(k.surface.handle, art.cursor_image('left'))
        assert app._d3d is None
        assert all(s._image_key is None for s in surfaces)
        assert rig.overlay.setOverlayRaw.call_args.args[0] == k.surface.handle
    finally:
        spatial.close()


def test_spatial_capture_hides_keyboard_and_both_cursors_until_eye_capture(tmp_path):
    h = Harness(tmp_path)
    rig = KeyboardRig(h.settings, h.overlay)
    app = make_app(rig, h.controller)
    k = rig.keyboard
    try:
        app_frame(app, InputFrame(pose()), 0)
        frame = InputFrame(pose(), {side: aim(k, key) for side, key in zip(HANDS, ('a', 'k'))})
        app_frame(app, frame, 0.1)
        surfaces = (k.surface, *k.cursors.values())
        assert all(s.visible for s in surfaces)
        before = k.plane.transform.copy()
        h.controller._begin_capture(CapturePlane(pose(z=-1), 0.5, 0.3), 0.2,
                                    unified=app.unified, keyboard=k)
        assert k.open and not any(s.visible for s in surfaces)
        grab = h.capture.capture.side_effect

        def clean_capture(plane):
            assert not any(s.visible for s in surfaces)
            return grab(plane)

        h.capture.capture.side_effect = clean_capture
        h.capture.frame_index.return_value += 1
        app_frame(app, frame, 0.3)
        h.capture.capture.assert_not_called()
        assert not any(s.visible for s in surfaces)
        h.capture.frame_index.return_value += 1
        app_frame(app, frame, 0.4)
        h.capture.capture.assert_not_called()
        assert not any(s.visible for s in surfaces)
        h.capture.frame_index.return_value += 1
        app_frame(app, frame, 0.5)
        h.capture.capture.assert_called_once()
        assert k.surface.visible and k.open
        app_frame(app, frame, 0.6)
        assert all(s.visible for s in surfaces)
        np.testing.assert_array_equal(k.plane.transform, before)
        rig.link.self_confirm_edit.assert_not_called()
    finally:
        k.close()
        app.unified.close()
        h.controller.close()


@pytest.mark.parametrize('winner, keyboard_z, result_z', [
    ('unified', -0.07, -0.11), ('keyboard', 0.03, 0.01), ('result', 0.03, 0.08),
])
@pytest.mark.parametrize('reader', [False, True])
def test_nearest_of_three_visible_surfaces_gets_each_hand(tmp_path, winner, keyboard_z, result_z, reader, monkeypatch):
    h = Harness(tmp_path)
    h.settings.set_many({'mount': 'space', 'keyboard_lang': 'en'})
    world, dispatch, _ = make_unified(h.settings, h.overlay)
    rig = KeyboardRig(h.settings, h.overlay)
    k, spatial = rig.keyboard, h.controller
    try:
        blank = InputFrame(pose())
        prepare_unified(world, blank)
        world.frame()
        k.prepare(blank, {}, unified=world)
        world_frame = panel_ray(world, 'confirm')
        point = world_frame.hand('right').pose[:3, 3] - np.array((0, 0, 0.32))
        key_uv = center(k._view.keys['a'].box)
        k._world = pose(*point) @ pose(-(key_uv[0] - 0.5) * k.plane.width,
                                      -(0.5 - key_uv[1]) * k.plane.height, keyboard_z)
        k.prepare(blank, {})
        k.frame()
        result_plane = CapturePlane(pose(*point) @ pose(z=result_z), 0.11, 0.11)
        spatial.result = SpatialResult(1, result_plane, (), result_plane.transform.copy())
        if reader:
            spatial.result.transform = pose(x=2)
            spatial._reader = ReaderState(spatial.result)
            monkeypatch.setattr(spatial, '_reader_plane', lambda head: result_plane)
        spatial.step(blank, 0, unified=world, keyboard=k)
        # The left hand independently types just below the unified panel.
        for now, trigger in ((0.1, False), (0.2, True), (0.3, False)):
            frame = panel_ray(world, 'confirm', trigger=trigger)
            frame.hands['left'] = aim(k, 'space', trigger=trigger)
            spatial.step(frame, now, unified=world, keyboard=k)
        assert bool(dispatch.called) == (winner == 'unified')
        assert spatial.result.original == (winner == 'result')
        expected = [call('append', text=' ')]
        if winner == 'keyboard':
            expected.append(call('append', text='a'))
        assert rig.link.self_confirm_edit.call_args_list == expected
    finally:
        k.close()
        world.close()
        spatial.close()


@pytest.mark.parametrize('reader', [False, True])
def test_keyboard_poke_takes_priority_over_closer_spatial_result(tmp_path, reader, monkeypatch):
    h = Harness(tmp_path)
    h.settings.set('keyboard_lang', 'en')
    rig = KeyboardRig(h.settings, h.overlay)
    k, spatial = rig.keyboard, h.controller
    try:
        rig.step(0)
        transform = k.plane.transform.copy()
        transform[:3, 3] = k.plane.local_to_world(center(k._view.keys['a'].box)) + transform[:3, 2] * 0.0465
        plane = CapturePlane(transform, 0.08, 0.08)
        spatial.result = SpatialResult(1, plane, (), transform)
        if reader:
            spatial.result.transform = pose(x=2)
            spatial._reader = ReaderState(spatial.result)
            monkeypatch.setattr(spatial, '_reader_plane', lambda head: plane)
        spatial.step(InputFrame(pose()), 0, keyboard=k)
        for now, depth in ((0.1, 0.03), (0.2, 0.002)):
            frame = InputFrame(pose(), {'left': aim(k, 'a', tip_depth=depth)})
            assert spatial._ray_hit(plane, frame.hand('left'))[0] < k.hits(frame)['left'].distance
            spatial.step(frame, now, keyboard=k)
            assert k._pointers['left'].poke
        rig.link.self_confirm_edit.assert_called_once_with('append', text='a')
        rig.pulse.assert_called_once_with('left', light=True)
    finally:
        k.close()
        spatial.close()


def test_other_hand_can_lock_the_keyboard_during_a_drag(rig):
    k = rig.keyboard
    left, right = aim(k, 'space'), aim(k, 'lock')
    rig.step(0.1, left=left, right=right)
    left = replace(left, grip=True, trigger=True)
    rig.step(0.2, left=left, right=right)
    left = replace(left, pose=pose(z=-0.02) @ left.pose)
    rig.step(0.3, left=left, right=replace(right, trigger=True))
    assert rig.settings.get('keyboard_locked') and k.held_sides == {'right'}
    assert Settings(rig.settings.path).get('keyboard_width') == pytest.approx(0.708)
    rig.step(0.4, left=left, right=right)
    assert not k.held_sides
    rig.pulse.assert_called_once_with('right', light=True)


@pytest.mark.parametrize('word', ('we', 'Quest'))
def test_enter_action_appends_raw_text_without_sending(rig, word):
    rig.tap('mode_zh', 0.1)
    for index, char in enumerate(word, 2):
        if char.isupper():
            rig.tap('shift', index / 10 - 0.04)
        rig.tap(char.lower(), index / 10)
    rig.tap('enter', 0.8)
    rig.link.self_confirm_edit.assert_called_once_with('append', text=word)
    rig.link.self_confirm_keyboard_action.assert_not_called()
    assert rig.keyboard.ime.mode == 'zh'


def test_ansi_geometry_and_caps(rig):
    k = rig.keyboard
    keys = k._view.keys
    rows = (
        (174, 0, '\x601234567890-=', None, 'backspace', 13),
        (268, 1.5, 'qwertyuiop[]', 'clear', '\\', 13.5),
        (362, 1.75, "asdfghjkl;'", 'caps', 'enter', 12.75),
        (456, 2.25, 'zxcvbnm,.?', 'shift', 'undo', 12.25),
    )
    unit = 1528 / 15
    for y, start, letters, left, right, end in rows:
        if left:
            assert keys[left].box == (16, y, round(11 + start * unit), y + 84)
        assert keys[right].box == (round(21 + end * unit), y, 1544, y + 84)
        for offset, name in enumerate(letters):
            u = start + offset
            assert keys[name].box == (round(21 + u * unit) if u else 16, y,
                                      round(11 + (u + 1) * unit), y + 84)
    assert keys['q'].box[0] - keys['1'].box[0] == pytest.approx(unit / 2, abs=1)
    assert keys['space'].box == (403, 550, 1004, 634)
    assert keys['q'].box[0] < keys['a'].box[0] < keys['z'].box[0]
    widths = [keys[char].box[2] - keys[char].box[0] for char in 'abcdefghijklmnopqrstuvwxyz']
    assert max(widths) - min(widths) <= 1
    assert keys['m'].box[2] < keys[','].box[0] < keys['.'].box[0] < keys['?'].box[0]
    rig.tap('shift', 0.1)
    rig.tap('caps', 0.2)
    assert k.ime.caps and not k.ime.shift and k._view.keys['caps'].active
    rig.tap('a', 0.3)
    rig.link.self_confirm_edit.assert_called_once_with('append', text='A')
    rig.tap('symbols', 0.4)
    for name in ('backspace', 'enter', 'undo', 'confirm', 'space', 'cursor_left', 'cursor_right', 'dictation'):
        assert k._view.keys[name].box == keys[name].box


def test_candidate_paging_uses_full_labels_and_global_indices(rig, monkeypatch):
    k = rig.keyboard
    words = ('今天中午',) + ('今天中午吃什么呀',) * 6 + ('今天中午吃什么', '明天中午吃什么呀')
    monkeypatch.setattr(k.ime, '_candidates',
                        lambda: tuple(_Candidate(word, 1) for word in words) if k.ime.composing_display else ())
    rig.tap('mode_zh', 0.1)
    rig.tap('j', 0.2)
    keys = k._view.keys
    assert keys['prev'].action is None
    for name in ('prev', 'next'):
        x0, y0, x1, y1 = keys[name].box
        assert y0 == 268 and y1 == 352 and x1 - x0 >= 120
    for slot, word in enumerate(words[:2]):
        key = keys[f'candidate_{slot}']
        assert key.label == f'{slot + 1} {word}'
        assert render.text_width(key.label, key.size, True) <= key.box[2] - key.box[0] - 26
    assert keys['candidate_0'].box[2] - keys['candidate_0'].box[0] < (
        keys['candidate_1'].box[2] - keys['candidate_1'].box[0])
    rig.tap('next', 0.3)
    second = k._view.keys['candidate_0']
    _, index, text = second.action
    assert index > 0 and text == words[index]
    rig.tap('prev', 0.4)
    assert k._view.keys['candidate_0'] == keys['candidate_0']
    rig.tap('next', 0.5)
    assert not k._activate('left', replace(second, action=('candidate_global', index, '过期')))
    rig.tap('candidate_0', 0.6)
    rig.link.self_confirm_edit.assert_called_once_with('append', text=words[index])
    assert k._cand_page == 0


def test_number_row_tracks_width_limited_pages(rig, monkeypatch):
    k = rig.keyboard
    words = tuple('候选项第' + str(index) + '号' for index in range(2)) + tuple('一二三四五六七八九十甲乙丙丁戊己庚')
    words = ('一个宽候选项' * 9,) + words
    monkeypatch.setattr(k.ime, '_candidates',
                        lambda: tuple(_Candidate(word, 1) for word in words) if k.ime.composing_display else ())
    rig.tap('mode_zh', 0.1)
    rig.tap('n', 0.2)
    assert k._view.keys['candidate_0'].action == ('candidate_global', 0, words[0])
    assert 'candidate_8' not in k._view.keys
    rig.tap('9', 0.3)
    rig.tap('0', 0.4)
    rig.link.self_confirm_edit.assert_not_called()
    rig.tap('=', 0.5)
    assert k._cand_page == 1
    page_two = k._view.keys
    start = page_two['candidate_0'].action[1]
    assert 0 < start < 9
    assert page_two['candidate_8'].label.startswith('9 ')
    assert 'candidate_9' not in page_two
    rig.tap('-', 0.6)
    assert k._cand_page == 0
    rig.tap('1', 0.7)
    rig.link.self_confirm_edit.assert_called_once_with('append', text=words[0])
    rig.tap('n', 0.8)
    rig.tap('=', 0.9)
    rig.tap('9', 1.0)
    assert rig.link.self_confirm_edit.call_args == call('append', text=words[start + 8])
    rig.tap('9', 1.1)
    assert rig.link.self_confirm_edit.call_args == call('append', text='9')


@pytest.mark.parametrize('page', [0, 1])
def test_all_nine_number_keys_select_visible_candidates(rig, monkeypatch, page):
    k = rig.keyboard
    words = tuple('一二三四五六七八九十甲乙丙丁戊己庚辛')
    k.ime.set_mode('zh')
    monkeypatch.setattr(k.ime, '_candidates',
                        lambda: tuple(_Candidate(word, 1) for word in words) if k.ime.composing_display else ())
    for slot in range(9):
        k.ime.input_key('n')
        k._refresh_view()
        if page:
            k._activate('left', k._view.keys['='])
            k._refresh_view()
        assert k._view.candidate_page == page
        key = str(slot + 1)
        assert k._activate('left', k._view.keys[key])
        assert rig.link.self_confirm_edit.call_args == call('append', text=words[page * 9 + slot])
        k._refresh_view()


def test_keyboard_correction_toggle_persists_and_refreshes_candidates(rig):
    k = rig.keyboard
    rig.tap('mode_zh', 0.1)
    for index, char in enumerate('nihsp'):
        rig.tap(char, 0.2 + 0.1 * index)
    assert k._view.keys['candidate_0'].label == '1 你好'
    rig.tap('correction', 0.7)
    assert not Settings(rig.settings.path).get('keyboard_pinyin_correction')
    assert not k.ime.pinyin_correction and not k._view.keys['correction'].active
    assert k._view.keys['correction'].label == STRINGS[k._ui_lang]['kb.corr.off']
    assert '你好' not in k.ime.all_candidates
    rig.settings.set('keyboard_pinyin_correction', True)
    rig.step(0.8)
    assert k.ime.pinyin_correction and k._view.keys['correction'].active
    assert k._view.keys['candidate_0'].label == '1 你好'


@pytest.mark.parametrize('mode', ['en', 'zh', 'ja'])
def test_shifted_keycaps_match_commits(mode):
    ime = TrilingualIME(mode)
    keys = '1234567890-=;,.?'
    view = art.keyboard_view(ime, {}, 'en', locked=False, poke_enabled=True, bg_alpha=1)
    assert ''.join(view.keys[key].sub_label for key in keys) == '!@#$%^&*()_+:<>/'
    for key in keys:
        ime.toggle_shift()
        view = art.keyboard_view(ime, {}, 'en', locked=False, poke_enabled=True, bg_alpha=1)
        assert ime.input_key(key).commit_text == view.keys[key].label
        assert not view.keys[key].sub_label


@pytest.mark.parametrize('reset', ['preview', 'cursor_left', 'cursor_right', 'pending_id', 'empty_draft'])
def test_overlay_clears_predictions_on_cursor_or_draft_change(rig, reset):
    k = rig.keyboard
    rig.payload = {'self': {'pending': '草稿', 'pending_id': 'draft'}}
    rig.tap('mode_zh', 0.1)
    rig.tap('n', 0.2)
    rig.tap('i', 0.3)
    rig.tap('space', 0.4)
    assert k.ime.is_predicting and 'candidate_0' in k._view.keys
    if reset == 'pending_id':
        rig.payload['self']['pending_id'] = 'new-draft'
        rig.step(0.5)
    elif reset == 'empty_draft':
        rig.payload['self']['pending'] = ''
        rig.step(0.5)
    else:
        rig.tap(reset, 0.5)
    assert not k.ime.is_predicting and 'candidate_0' not in k._view.keys


def test_oversize_candidate_uses_the_full_bar_and_keeps_its_label(rig, monkeypatch):
    k = rig.keyboard
    sentence = '今天中午吃什么呀' * 12
    monkeypatch.setattr(k.ime, '_candidates',
                        lambda: (_Candidate(sentence, 1),) if k.ime.composing_display else ())
    rig.tap('mode_zh', 0.1)
    rig.tap('j', 0.2)
    key = k._view.keys['candidate_0']
    assert key.box == (16, 86, 1544, 152)
    assert key.size == 18 and key.label == '1 ' + sentence
    image = art.render_keyboard(k._view)
    assert art.TEXT in {color for _, color in image.crop(key.box).getcolors(65536)}


def test_preview_cursor_edits_and_repeat_follow_controller_clicks(rig, monkeypatch):
    k = rig.keyboard
    own = {'pending_id': 'draft', 'pending': '今天天气很好'}
    rig.payload = {'self': own}

    def edit(op, *, text='', count=1, cursor=None):
        own['pending'], _ = edit_source(own['pending'], op, text, count, cursor)

    rig.link.self_confirm_edit.side_effect = edit
    monkeypatch.setattr(k.ime, '_candidates',
                        lambda: (_Candidate('非常', 1),) if k.ime.composing_display else ())
    rig.step(0.1)
    layout = art.preview_layout(k._view)
    rig.tap('preview', 0.2, x=layout['char_xs'][2])
    assert k._view.cursor_pos == 2
    rig.tap('mode_zh', 0.3)
    rig.tap('f', 0.4)
    assert k._view.composing == 'f'
    rig.tap('candidate_0', 0.5)
    rig.link.self_confirm_edit.assert_called_once_with('insert', text='非常', cursor=2)
    assert k._view.draft == '今天非常天气很好' and k._view.cursor_pos == 4
    rig.tap('cursor_left', 0.6)
    assert k._view.cursor_pos == 3
    rig.tap('cursor_right', 0.7)
    assert k._view.cursor_pos == 4
    rig.tap('backspace', 0.8)
    assert k._view.draft == '今天非天气很好' and k._view.cursor_pos == 3
    rig.link.self_confirm_edit.assert_called_with('backspace', count=1, cursor=4)

    rig.tap('f', 0.9)
    layout = art.preview_layout(k._view)
    assert layout['compose_width'] > 0
    rig.tap('preview', 1.0, x=layout['char_xs'][5])
    assert not k._view.composing and k._view.cursor_pos == 5
    left = aim(k, 'cursor_left')
    rig.step(1.1, left=left)
    left = replace(left, trigger=True)
    rig.step(1.2, left=left)
    assert k._view.cursor_pos == 4
    rig.step(1.7, left=left)
    assert k._view.cursor_pos == 3
    rig.step(1.8, left=replace(left, trigger=False))
    own['pending_id'] = 'new-draft'
    rig.step(1.9)
    assert k._view.cursor_pos is None


def test_preview_scroll_keeps_inline_composition_and_exact_boundaries(rig):
    view = replace(rig.keyboard._view, draft='今天天气很好' * 20,
                   cursor_pos=50, composing='feichang', status='发送中…')
    layout = art.preview_layout(view)
    start, end = layout['vis_start'], layout['vis_end']
    assert 0 < start < 50 < end < len(view.draft) and layout['scroll_x'] > 0
    assert layout['char_xs'][-1] < layout['right']
    assert art.preview_cursor_at_x(view, art.PREVIEW_BOX[0]) == start
    assert art.preview_cursor_at_x(view, art.PREVIEW_BOX[2]) == end
    for offset, x in enumerate(layout['char_xs']):
        assert art.preview_cursor_at_x(view, x) == start + offset
    assert art.preview_cursor_at_x(view, layout['caret_x'] + layout['compose_width'] / 2) == 50
    image = art.render_keyboard(view)
    assert image.getpixel((round(layout['caret_x']), 30)) == art.hud.AMBER


def test_vr_dictation_toggles_from_both_surfaces(rig):
    app = make_app(rig)
    rig.settings.set_many({'mount': 'space', 'ui_language': 'zh-CN'})
    payload = {'modes': {'self': 'running'}, 'self': {}}
    rig.payload = payload
    app.link.snapshot.return_value = payload
    blank = InputFrame(pose())
    try:
        app_frame(app, blank, 0.1)
        assert app.unified._view['buttons']['dictation'] == ('口述', ('dictation_toggle',), False)
        for timestamp, trigger in ((0.2, False), (0.21, True), (0.22, False)):
            app_frame(app, panel_ray(app.unified, 'dictation', trigger=trigger), timestamp)
        rig.link.self_dictation.assert_called_once_with('toggle')
        payload['self'].update(dictation_status='listening', dictation_preview='听写预览')
        app.link.version = 1
        app_frame(app, blank, 0.3)
        assert app.unified._view['buttons']['dictation'] == ('结束口述', ('dictation_toggle',), True)
        k = rig.keyboard
        assert k._view.keys['dictation'].active and k._view.keys['dictation'].label == '结束'
        assert k._view.placeholder == '听写预览'
        assert app.unified._view['own'][0][1][0][0] == '听写预览'
        rig.tap('dictation', 0.4)
        assert rig.link.self_dictation.call_args_list == [call('toggle'), call('toggle')]
        payload['self']['dictation_status'] = 'thinking'
        app.link.version = 2
        app_frame(app, blank, 0.5)
        assert app.unified._view['buttons']['dictation'] == ('整理中…', None, False)
        assert k._view.keys['dictation'].label == '整理中…'
        assert k._view.keys['dictation'].action is None
    finally:
        app.unified.close()


def test_pinyin_candidate_and_uncommitted_confirm_use_mainlink_fifo(rig, monkeypatch):
    link = MainLink(udp_port=0)
    k = rig.keyboard
    k.link = link
    requests = []
    confirmed = Event()
    worker = Thread(target=link._self_action_loop, daemon=True)

    def request(path, body, timeout):
        requests.append((path, body))
        if path.endswith('/edit'):
            revision = len(requests)
            return True, {'self_action_at': revision, 'self': {
                'pending_id': 'manual-draft', 'pending_revision': revision,
                'pending': ''.join(req['text'] for _, req in requests),
            }}
        confirmed.set()
        return True, {}

    monkeypatch.setattr(link, 'request', request)
    try:
        rig.tap('mode_zh', 0.1)
        assert Settings(rig.settings.path).get('keyboard_lang') == 'zh'
        rig.tap('n', 0.2)
        rig.tap('i', 0.3)
        name = next(name for name, key in k._view.keys.items()
                    if key.action and key.action[0] == 'candidate_global' and key.action[2] == '你')
        rig.tap(name, 0.4)
        for now, letter in zip((0.5, 0.6, 0.7), 'hao'):
            rig.tap(letter, now)
        assert k.ime.composing_display == 'hao'
        first = k.ime.candidates_page[0]
        rig.tap('confirm', 0.8)
        assert k.ime.composing_display == '' and link._self_actions.qsize() == 3
        worker.start()
        assert confirmed.wait(3)
        assert requests == [
            ('/api/self-confirm/edit', {'op': 'append', 'text': '你'}),
            ('/api/self-confirm/edit', {'op': 'append', 'text': first}),
            ('/api/self-confirm/confirm', {'pending_id': 'manual-draft', 'revision': 2}),
        ]
    finally:
        link.stop()
        if worker.ident is not None:
            worker.join(2)
