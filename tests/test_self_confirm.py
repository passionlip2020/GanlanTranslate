"""Draft identity, confirmation races, and the shared HTTP/UDP contract."""

import asyncio
from dataclasses import replace
from itertools import combinations
import json
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import openvr
import pytest

import config
import plugin_manager
import recognition_handler as recognition
import vr_bridge
import word_settings
from ipc_client import IPCClient
from ui import app as web
from vr_overlay import render
from vr_overlay.link import MainLink
from vr_overlay.main import OverlayApp, wrist_transform
from vr_overlay.settings import DEFAULTS, POSE_KEYS, SPACE_POSE_KEYS, Settings
from vr_overlay.spatial_input import HandInput, InputFrame
from vr_overlay.strings import STRINGS, translator
from vr_overlay.unified_overlay import UnifiedOverlay, axis_rotation
from test_self_correction import chatbox, emit, eventually, runtime


def draft_version(callback):
    draft = callback.pending_payload()
    return {'pending_id': draft['pending_id'], 'revision': draft['pending_revision']}


@pytest.fixture
def confirm(runtime, monkeypatch):
    monkeypatch.setattr(config, 'SELF_CONFIRM_BEFORE_SEND', True)
    monkeypatch.setattr(config, 'PREFERRED_ASR_BACKEND', 'local')
    monkeypatch.setattr(config, 'SECONDARY_TARGET_LANGUAGE', 'ja')
    monkeypatch.setattr(config, 'ENABLE_REVERSE_TRANSLATION', True)
    monkeypatch.setattr(config, 'CONFIG_APPLIED_AT_MS', config.BACKEND_BOOT_MS)
    return runtime


def test_disabled_keeps_automatic_route_without_draft_work(runtime, monkeypatch):
    monkeypatch.setattr(config, 'SELF_CONFIRM_BEFORE_SEND', False)
    monkeypatch.setattr(config, 'SELF_CORRECTION_MODE', 'off')
    monkeypatch.setattr(config, 'ENABLE_TRANSLATION', False)
    monkeypatch.setattr(runtime.callback, '_handle_confirm_recognition', Mock(side_effect=AssertionError))
    emit(runtime, 'automatic')
    assert chatbox(runtime) == ['automatic']
    assert runtime.state.pending_self_draft is None


def test_mode_toggle_keeps_last_published_utterance_editable_when_no_draft(runtime, monkeypatch):
    monkeypatch.setattr(config, 'SELF_CONFIRM_BEFORE_SEND', False)

    async def run():
        runtime.callback.loop = asyncio.get_running_loop()
        emit(runtime, '我吃苹果。')
        await eventually(lambda: len(chatbox(runtime)) == 1)
        runtime.callback.set_confirm_mode(True)
        emit(runtime, '修正识别，把苹果改成梨')
        await eventually(lambda: len(chatbox(runtime)) == 2)
        assert runtime.state.subtitles_state['original'] == '我吃梨。'
        assert runtime.callback.pending_payload()['pending'] == ''
    asyncio.run(run())


def test_only_filtered_final_reaches_draft_and_joins_across_vad(confirm, monkeypatch):
    monkeypatch.setattr(config, 'SELF_ASR_GLOSSARY_FIX_ENABLED', True)
    monkeypatch.setattr(config, 'TRANSLATE_PARTIAL_RESULTS', True)
    monkeypatch.setattr(config, 'SHOW_PARTIAL_RESULTS', True)
    partial = Mock(side_effect=AssertionError)
    detector = Mock(side_effect=AssertionError)
    monkeypatch.setattr(confirm.callback, '_handle_partial_result', partial)
    monkeypatch.setattr(confirm.state.language_detector, 'detect', detector)
    monkeypatch.setattr(word_settings, 'get_hot_words', lambda: {'languages': {'zh-CN': {'custom': ['周雨桐']}}})
    plugin_manager.filter_source.side_effect = lambda text: '' if text == '切换字幕' else text
    emit(confirm, '周雨桐来了，正在', final=False)
    emit(confirm, '周宇桐来了。')
    section = confirm.callback.pending_payload()
    assert section['pending'] == '周雨桐来了。'
    assert section['pending_correction']['glossary_applied'] == [{'from': '周宇桐', 'to': '周雨桐'}]
    plugin_manager.filter_source.assert_called_with('周雨桐来了。')
    confirm.callback.on_session_stopped()
    confirm.callback.on_session_started()
    emit(confirm, '切换字幕')
    assert confirm.callback.pending_payload()['pending_revision'] == 1
    emit(confirm, '我去接她')
    emit(confirm, '。')
    emit(confirm, 'See you')
    emit(confirm, 'tomorrow.')
    result = confirm.callback.pending_payload()
    assert result['pending'] == '周雨桐来了。我去接她。See you tomorrow.'
    assert result['pending_id'] == section['pending_id'] and result['pending_revision'] == 5
    detector.assert_not_called()
    partial.assert_not_called()
    confirm.udp.send_message.assert_not_called()
    client = web.app.test_client()
    assert client.get('/api/subtitles').json['self'] == result
    assert web._vr_payload()['self']['pending'] == result['pending']


def test_confirm_claim_is_atomic_and_freezes_full_pipeline(confirm):
    async def run():
        confirm.callback.loop = asyncio.get_running_loop()
        worker, release = Event(), Event()
        def translate(text):
            worker.set()
            assert release.wait(3)
            return f'primary/{text}'
        confirm.state.translation_api.output = translate
        client = web.app.test_client()
        emit(confirm, '第一句。')
        old = draft_version(confirm.callback)
        assert client.post('/api/self-confirm/confirm', json=old).status_code == 202
        assert client.post('/api/self-confirm/confirm', json=old).status_code == 409
        try:
            await asyncio.to_thread(worker.wait, 3)
            assert worker.is_set()
            emit(confirm, '下一句。')
            new = draft_version(confirm.callback)
            assert new['pending_id'] != old['pending_id']
            assert client.post('/api/self-confirm/confirm', json=new).status_code == 409
            assert not chatbox(confirm)
        finally:
            release.set()
        await eventually(lambda: len(chatbox(confirm)) == 1)
        assert 'primary/第一句。' in chatbox(confirm)[0] and 'second/第一句。' in chatbox(confirm)[0]
        assert confirm.state.subtitles_state['original'] == '第一句。'
        assert confirm.state.subtitles_state['reverse_translated'] == 'back/primary/第一句。'
        assert confirm.callback.pending_payload()['pending'] == '下一句。'
        assert len(confirm.state.translator.get_contexts()) == 1
        assert len(confirm.state.secondary_translator.get_contexts()) == 1
        assert client.post('/api/self-confirm/clear', json=old).status_code == 409
        assert client.post('/api/self-confirm/clear', json=new).status_code == 200
        assert confirm.callback.pending_payload()['pending'] == ''
        assert len(chatbox(confirm)) == 1
    asyncio.run(run())


@pytest.mark.parametrize('send_failure', [False, True])
def test_confirm_failure_preserves_retry_and_next_draft(confirm, monkeypatch, send_failure):
    async def run():
        confirm.callback.loop = asyncio.get_running_loop()
        client = web.app.test_client()
        emit(confirm, '草稿。')
        before = draft_version(confirm.callback)
        if send_failure:
            failing = Mock(side_effect=OSError('UDP unavailable'))
            monkeypatch.setattr(confirm.udp, 'send_message', failing)
            expected = 'send_failed'
        else:
            confirm.state.secondary_translation_api.output = lambda text: '[ERROR] failed'
            expected = 'secondary_failed'
        assert client.post('/api/self-confirm/confirm', json=before).status_code == 202
        emit(confirm, '保留这句。')
        await eventually(lambda: confirm.callback.pending_payload()['confirm_status'] == expected)
        assert not confirm.state.translator.get_contexts()
        assert confirm.callback.pending_payload()['pending'] == '草稿。'
        assert client.post('/api/self-confirm/confirm', json=before).status_code == 409
        if send_failure:
            failing.reset_mock(side_effect=True)
        else:
            confirm.state.secondary_translation_api.output = lambda text: f'second/{text}'
        assert client.post('/api/self-confirm/confirm', json=draft_version(confirm.callback)).status_code == 202
        await eventually(lambda: len(chatbox(confirm)) == 1)
        assert confirm.callback.pending_payload()['pending'] == '保留这句。'
    asyncio.run(run())


@pytest.mark.parametrize('invalidate', ['mode', 'stop', 'mute'])
@pytest.mark.parametrize('transport', ['udp', 'ipc'])
def test_invalidation_discards_a_confirm_at_transport_boundary(confirm, monkeypatch, invalidate, transport):
    async def run():
        callback = confirm.callback
        callback.loop = asyncio.get_running_loop()
        started, release = asyncio.Event(), asyncio.Event()
        original_send = recognition.osc_manager.send_text
        if transport == 'ipc':
            ipc = IPCClient()
            ipc._mode = 'delegate'
            ipc._delegate_osc_enabled = True
            ipc._writer = SimpleNamespace(write=Mock(), drain=AsyncMock())
            monkeypatch.setattr(recognition.osc_manager, '_ipc_client', ipc)

        async def blocked_send(*args, **kwargs):
            started.set()
            await release.wait()
            return await original_send(*args, **kwargs)

        monkeypatch.setattr(recognition.osc_manager, 'send_text', blocked_send)
        client = web.app.test_client()
        emit(confirm, '不应发出。')
        assert client.post('/api/self-confirm/confirm', json=draft_version(callback)).status_code == 202
        try:
            await asyncio.wait_for(started.wait(), timeout=3)
            emit(confirm, '尚未确认。')
            if invalidate == 'mode':
                assert client.post('/api/self-confirm/mode', json={'enabled': False}).status_code == 200
            elif invalidate == 'stop':
                callback.close_outputs()
            else:
                callback.discard_pending_outputs()
        finally:
            release.set()
        await asyncio.sleep(0)
        assert callback.pending_payload()['pending'] == ''
        assert chatbox(confirm) == []
        if transport == 'ipc':
            ipc._writer.write.assert_not_called()
    asyncio.run(run())


def test_mode_flip_discards_queued_automatic_partial(confirm, monkeypatch):
    callback = confirm.callback
    client = web.app.test_client()
    monkeypatch.setattr(config, 'SELF_CONFIRM_BEFORE_SEND', False)
    monkeypatch.setattr(config, 'SHOW_PARTIAL_RESULTS', True)
    monkeypatch.setattr(config, 'TRANSLATE_PARTIAL_RESULTS', False)
    osc = recognition.osc_manager
    osc.reset_runtime_state()
    monkeypatch.setattr(osc, '_cooldown_seconds', 100)
    monkeypatch.setattr(osc, '_last_send_time', recognition.time.time())
    try:
        emit(confirm, '自动半句', final=False)
        assert osc._pending_message.ongoing
        assert client.post('/api/self-confirm/mode', json={'enabled': True}).status_code == 200
        assert osc._pending_message is None
        osc._flush_pending_message()
        assert chatbox(confirm) == []
    finally:
        osc.reset_runtime_state()


def test_local_origin_version_and_audio_direct_rejection(confirm, monkeypatch):
    client = web.app.test_client()
    endpoint = '/api/self-confirm/mode'
    assert client.post(endpoint, json={'enabled': True}, headers={'Origin': 'https://elsewhere.test'}).status_code == 403
    assert client.post(endpoint, json={'enabled': True}, environ_overrides={'REMOTE_ADDR': '10.0.0.4'}).status_code == 403
    assert client.post(endpoint, data='{}').status_code == 415
    assert client.post(endpoint, json={'enabled': 'true'}).status_code == 400
    assert client.post('/api/self-confirm/clear', json={'pending_id': 'a' * 32, 'revision': True}).status_code == 400
    confirm.state.current_asr_backend = 'custom_audio'
    assert client.get('/api/status').json['self_confirm_supported'] is False
    assert client.post(endpoint, json={'enabled': True}).status_code == 409
    emit(confirm, 'direct audio was already translated')
    assert confirm.callback.pending_payload()['pending'] == ''
    assert not chatbox(confirm)
    assert client.post(endpoint, json={'enabled': False}).status_code == 200


def test_udp_trims_history_and_uses_exact_version_for_oversize_drafts(confirm):
    emit(confirm, '全文' * 14000)
    payload = web._vr_payload()
    payload['others']['lines'] = [{'original': 'history' * 10000}]
    over = json.loads(vr_bridge._encode(payload))
    assert over['others']['lines'] == []
    assert over['self']['pending'] == '' and over['self']['pending_http']
    link = MainLink.__new__(MainLink)
    link.request = Mock(return_value=(True, {'self': dict(payload['self'], pending_revision=999)}))
    link._complete_pending_payload(over)
    assert over['self']['pending_http']
    link.request.return_value = (True, payload)
    link._complete_pending_payload(over)
    assert 'pending_http' not in over['self']
    assert over['self']['pending'] == payload['self']['pending']


PANEL_PAYLOAD = {
    'self_confirm_mode': True,
    'self': {'pending': 'Ready to send', 'pending_id': 'a' * 32, 'pending_revision': 2,
             'confirm_status': 'ready', 'pending_correction': {'can_undo': True}},
    'others': {'lines': [{'original': 'Exit', 'translated': 'This way out'}]},
}


@pytest.fixture
def panel_app():
    app = OverlayApp.__new__(OverlayApp)
    app.link = Mock()
    app.settings = Settings(None)
    app.settings.set('mount', 'space')
    overlay = Mock()
    overlay.createOverlay.side_effect = lambda key, _: key
    upload = Mock(return_value=True)
    app.unified = UnifiedOverlay(app.settings, overlay, upload, wrist_transform, app.on_action,
                                 prefix='test', hover_texture=lambda: False)
    try:
        yield app, upload
    finally:
        app.unified.close()


def prepare_panel(panel, sample=None):
    panel.prepare(sample if sample is not None else InputFrame(np.eye(4)), PANEL_PAYLOAD,
                  visible=True, ui_lang='en', version=1, scroll=0, dashboard=False, capturing=False)
    panel.frame()


def aim_panel(panel, button, *, trigger=False, grip=False):
    x0, y0, x1, y1 = panel._view['button_boxes'][button]
    width, height = render.UNIFIED_SIZE
    target = panel.anchor_plane.local_to_world(((x0 + x1) / (2 * width), (y0 + y1) / (2 * height)))
    hand = panel.plane.transform.copy()
    hand[:3, 3] = target + hand[:3, 2] * 0.4
    hand[:3, :3] = hand[:3, :3] @ axis_rotation('x', -panel.settings.get('ray_pitch_offset'))
    return InputFrame(np.eye(4), {'right': HandInput(hand, trigger, grip)})


def test_overlay_settings_persist_clamp_wrap_and_reset_independently(tmp_path):
    path = tmp_path / 'settings.json'
    settings = Settings(path)
    assert dict(settings.data) == DEFAULTS
    settings.set_many({
        'space_width': 9, 'space_x': -9, 'space_y': 9, 'space_z': -9,
        'space_pitch': 190, 'space_yaw': -190, 'space_roll': 540, 'space_locked': True,
        'wrist_width': 0.5, 'wrist_offset_x': 9, 'wrist_offset_y': -9, 'wrist_offset_z': 9,
        'wrist_along': 0.2, 'wrist_out': 0.1, 'wrist_up': 0.1, 'wrist_roll': 5,
        'wrist_pitch': 10, 'wrist_yaw': -15, 'wrist_spin': 30, 'panel_bg_alpha': 0,
        'ray_pitch_offset': -100, 'space_follow_head_y': True,
    })
    settings = Settings(path)
    assert [settings.get(key) for key in SPACE_POSE_KEYS] == [1.40, -1.20, 0.80, -1.50, -170, 170, -180]
    assert [settings.get(key) for key in POSE_KEYS] == [0.4, 0.2, 0.1, 0.1, 0.25, -0.25, 0.35, 5, 10, -15, 30]
    assert settings.get('space_locked') is True and settings.get('panel_bg_alpha') == 0
    assert settings.get('ray_pitch_offset') == -60 and settings.get('space_follow_head_y') is True
    settings.adjust('ray_pitch_offset', 100)
    assert settings.get('ray_pitch_offset') == 30
    settings.reset_wrist_pose()
    assert all(settings.get(key) == DEFAULTS[key] for key in POSE_KEYS)
    assert settings.get('space_width') == 1.40
    settings.reset_space_pose()
    settings = Settings(path)
    assert all(settings.get(key) == DEFAULTS[key] for key in SPACE_POSE_KEYS + POSE_KEYS)
    assert settings.get('space_locked') is True and settings.get('panel_bg_alpha') == 0


@pytest.mark.parametrize('value', ['true', 'false', 1, 0, None, []])
@pytest.mark.parametrize('key', ['space_locked', 'space_follow_head_y'])
def test_space_toggles_require_a_real_boolean(tmp_path, key, value):
    path = tmp_path / 'settings.json'
    path.write_text(json.dumps({key: value}), encoding='utf-8')
    settings = Settings(path)
    assert settings.get(key) is False
    settings.set(key, True)
    settings.set(key, value)
    assert settings.get(key) is False


def test_space_world_pose_uses_hmd_basis_and_yaw_pitch_roll_order(panel_app):
    app, _ = panel_app
    panel = app.unified
    app.settings.set_many({'space_x': 0.3, 'space_y': -0.1, 'space_z': 2, 'space_width': 0.9,
                           'space_pitch': 90, 'space_yaw': 90, 'space_roll': -90})
    head = np.array([[0., 0, 1, 2], [0, 1, 0, 3], [-1, 0, 0, 4], [0, 0, 0, 1]])
    prepare_panel(panel, InputFrame(head))
    expected = np.array([[0., -1, 0, 1.65], [0, 0, -1, 2.7], [1, 0, 0, 3.7], [0, 0, 0, 1]])
    np.testing.assert_allclose(panel.plane.transform, expected, atol=1e-12)
    assert panel.plane.width == 0.9
    assert panel.plane.height == pytest.approx(0.9 * render.UNIFIED_SIZE[1] / render.UNIFIED_SIZE[0])
    assert (np.linalg.inv(head) @ panel.plane.transform)[2, 3] == pytest.approx(-0.35)


@pytest.mark.parametrize('follow_head', [False, True])
def test_space_tracks_standing_origin_before_and_after_grip(panel_app, follow_head):
    app, _ = panel_app
    panel = app.unified
    app.settings.set('space_follow_head_y', follow_head)
    head = np.eye(4)
    head[1, 3] = 1.6
    prepare_panel(panel, InputFrame(head, standing_from_raw=np.eye(4)))
    initial = panel.plane.transform.copy()

    raise_origin = np.eye(4)
    raise_origin[1, 3] = 1.5
    head = raise_origin @ head
    prepare_panel(panel, InputFrame(head, standing_from_raw=raise_origin))
    expected = raise_origin @ initial
    np.testing.assert_allclose(panel.plane.transform, expected)
    head[:3, :3] = axis_rotation('y', 150) @ axis_rotation('x', -35)
    prepare_panel(panel, InputFrame(head, standing_from_raw=raise_origin.copy()))
    np.testing.assert_array_equal(panel.plane.transform, expected)

    side_shift = np.eye(4)
    side_shift[0, 3] = 0.42
    standing = side_shift @ raise_origin
    head = side_shift @ head
    prepare_panel(panel, InputFrame(head, standing_from_raw=standing))
    expected = side_shift @ expected
    np.testing.assert_allclose(panel.plane.transform, expected)

    for grip in (False, True):
        frame = replace(aim_panel(panel, 'mode', grip=grip), head=head, standing_from_raw=standing)
        panel.interact(frame, panel.hits(frame, (), {}))
    assert panel.held_side == 'right'
    drag = np.eye(4)
    drag[:3, 3] = (-0.15, 0.22, -0.08)
    hand = drag @ frame.hand('right').pose
    head = head.copy()
    head[1, 3] += 0.3
    for grip in (True, False):
        frame = InputFrame(head, {'right': HandInput(hand, False, grip)}, standing_from_raw=standing)
        prepare_panel(panel, frame)
        panel.interact(frame, {})
    expected = drag @ expected
    prepare_panel(panel, frame)
    np.testing.assert_allclose(panel.plane.transform, expected, atol=1e-12)

    # Keep the last valid origin through a temporary missing sample.
    prepare_panel(panel, replace(frame, standing_from_raw=None))
    recenter = np.eye(4)
    recenter[:3, 3] = (-0.18, -0.24, 0.04)
    head, standing = recenter @ head, recenter @ standing
    prepare_panel(panel, InputFrame(head, standing_from_raw=standing))
    expected = recenter @ expected
    np.testing.assert_allclose(panel.plane.transform, expected, atol=1e-12)
    head[1, 3] += 0.1
    prepare_panel(panel, InputFrame(head, standing_from_raw=standing))
    assert panel.plane.transform[1, 3] == pytest.approx(expected[1, 3] + (0.025 if follow_head else 0))


def test_space_head_height_follows_smoothly_and_reset_rebases(panel_app):
    app, _ = panel_app
    panel = app.unified
    prepare_panel(panel)
    head = np.eye(4)
    head[1, 3] = 1.5
    app.settings.set('space_follow_head_y', True)
    prepare_panel(panel, InputFrame(head))
    before = panel.plane.transform.copy()
    head[1, 3] = 1.9
    prepare_panel(panel, InputFrame(head))
    assert panel.plane.transform[1, 3] == pytest.approx(before[1, 3] + 0.10)
    for _ in range(50):
        prepare_panel(panel, InputFrame(head))
    np.testing.assert_allclose(panel.plane.transform[:3, 3], before[:3, 3] + (0, 0.4, 0), atol=1e-6)
    panel.reset_space()
    prepare_panel(panel, InputFrame(head))
    np.testing.assert_allclose(panel.plane.transform[:3, 3], (0, 1.7, -1.05))
    prepare_panel(panel, InputFrame(head))
    assert panel.plane.transform[1, 3] == pytest.approx(1.7)


@pytest.mark.parametrize('adjust_first', [False, True])
def test_space_drag_continuity_and_settings_reset(panel_app, adjust_first):
    app, _ = panel_app
    panel, settings = app.unified, app.settings
    adjustments = {'space_width': 0.75, 'space_x': 0.10, 'space_y': 0.12, 'space_z': 0.18,
                   'space_pitch': 20, 'space_yaw': -27, 'space_roll': 12}
    if adjust_first:
        settings.set_many(adjustments)
    prepare_panel(panel)
    start = panel.plane.transform.copy()
    for grip in (False, True):
        sample = aim_panel(panel, 'mode', grip=grip)
        hits = panel.hits(sample, (), {})
        assert hits['right'][4]
        panel.interact(sample, hits)
        np.testing.assert_array_equal(panel.plane.transform, start)
    assert panel.held_side == 'right'
    panel.interact(sample, {})
    np.testing.assert_allclose(panel.plane.transform, start, atol=1e-12)
    motion = np.array([[0., -1, 0, 0.21], [1, 0, 0, -0.1], [0, 0, 1, -0.2], [0, 0, 0, 1]])
    moved_hand = motion @ sample.hand('right').pose
    panel.interact(InputFrame(sample.head, {'right': HandInput(moved_hand, False, True)}), {})
    moved = motion @ start
    np.testing.assert_allclose(panel.plane.transform, moved, atol=1e-12)
    panel.interact(InputFrame(sample.head, {'right': HandInput(moved_hand, False, False)}), {})
    prepare_panel(panel)
    np.testing.assert_allclose(panel.plane.transform, moved, atol=1e-12)
    np.testing.assert_allclose(panel.space_base, motion @ np.array([
        [1., 0, 0, 0], [0, 1, 0, -0.20], [0, 0, 1, -1.05], [0, 0, 0, 1],
    ]), atol=1e-12)
    if not adjust_first:
        settings.set_many(adjustments)
        prepare_panel(panel)
        np.testing.assert_allclose(panel.plane.transform[:3, 3], [-0.12 + 0.41, 0., -1.07], atol=1e-12)
        np.testing.assert_allclose(panel.plane.transform[:3, :3].T @ panel.plane.transform[:3, :3],
                                   np.eye(3), atol=1e-12)
        assert not np.allclose(panel.plane.transform[:3, :3], moved[:3, :3])

    app.on_action(('lock',))
    app.on_action(('reset_pose',))
    assert panel.space_base is None and settings.get('space_locked') is True
    assert all(settings.get(key) == DEFAULTS[key] for key in SPACE_POSE_KEYS)
    new_head = np.eye(4)
    new_head[0, 3] = 1.2
    prepare_panel(panel, InputFrame(new_head))
    np.testing.assert_allclose(panel.plane.transform[:3, 3], [1.2, -0.20, -1.05])


def test_space_lock_blocks_and_cancels_grip_but_preserves_trigger(panel_app):
    app, upload = panel_app
    panel = app.unified
    prepare_panel(panel)
    for grip in (False, True):
        sample = aim_panel(panel, 'mode', grip=grip)
        panel.interact(sample, panel.hits(sample, (), {}))
    assert panel.held_side == 'right'
    before = panel.plane.transform.copy()
    app.settings.set('space_locked', True)
    stale = panel.hits(sample, (), {})
    assert not stale['right'][4]
    moved = sample.hand('right').pose.copy()
    moved[0, 3] += 0.15
    assert not panel.interact(InputFrame(sample.head, {'right': HandInput(moved, False, True)}), stale)
    assert panel.held_side is None
    np.testing.assert_array_equal(panel.plane.transform, before)
    prepare_panel(panel)
    assert panel._view['buttons']['lock'] == ('Locked', ('lock',), True)
    assert sum(call.args[0] == 'test.unified' for call in upload.call_args_list) == 2

    for button in ('confirm', 'lock'):
        for trigger, grip in ((False, False), (True, True), (False, True)):
            sample = aim_panel(panel, button, trigger=trigger, grip=grip)
            hit = panel.hits(sample, (), {})['right']
            assert hit[2] == button and not hit[4]
            panel.interact(sample, {'right': hit})
    app.link.self_confirm_action.assert_called_once_with('confirm', 'a' * 32, 2)
    assert app.settings.get('space_locked') is False
    prepare_panel(panel)
    assert panel._view['buttons']['lock'] == ('Lock', ('lock',), False)
    sample = aim_panel(panel, 'mode', grip=True)
    panel.interact(sample, panel.hits(sample, (), {}))
    assert panel.held_side is None  # A new grip press is required after unlocking.


@pytest.mark.parametrize(('side', 'basis'), [
    ('left', [[0, 0, -1], [0, -1, 0], [-1, 0, 0]]),
    ('right', [[0, 0, 1], [0, -1, 0], [1, 0, 0]]),
])
def test_wrist_offsets_follow_rotated_reading_axes(panel_app, side, basis):
    app, _ = panel_app
    settings = app.settings
    zero = wrist_transform(side, settings)
    # At the neutral reading pose each tracked controller maps its own card basis to the reader's basis.
    np.testing.assert_array_equal(zero[:3, :3], basis)
    wrist = np.eye(4)
    wrist[:3, :3] = zero[:3, :3].T
    settings.set_many({'mount': side + '_wrist', 'gaze_only': False, 'wrist_width': 0.4})
    for angles in ({}, {'wrist_roll': 17, 'wrist_pitch': 23, 'wrist_yaw': -31, 'wrist_spin': 40}):
        settings.set_many(dict(angles, wrist_offset_x=0, wrist_offset_y=0, wrist_offset_z=0))
        before = wrist @ wrist_transform(side, settings)
        for axis, key in enumerate(('wrist_offset_x', 'wrist_offset_y', 'wrist_offset_z')):
            settings.set(key, 0.12)
            prepare_panel(app.unified, InputFrame(np.eye(4), wrists={side: wrist}))
            after = app.unified.plane.transform
            np.testing.assert_allclose(after[:3, 3] - before[:3, 3], before[:3, axis] * 0.12, atol=1e-12)
            np.testing.assert_array_equal(after[:3, :3], before[:3, :3])
            assert app.unified.plane.width == 0.4 and 'lock' not in app.unified._view['buttons']
            settings.set(key, 0)
    settings.set('wrist_offset_z', 0.35)
    app.on_action(('reset_pose',))
    assert all(settings.get(key) == DEFAULTS[key] for key in POSE_KEYS)


def boxes_overlap(left, right):
    return (max(left[0], right[0]) <= min(left[2], right[2])
            and max(left[1], right[1]) <= min(left[3], right[3]))


def colors_in(image, box):
    crop = image.crop(box)
    return {color for _, color in crop.getcolors(crop.width * crop.height)}


def test_transparent_overlay_keeps_only_text_confirm_and_hover_visible(panel_app):
    app, upload = panel_app
    panel = app.unified
    prepare_panel(panel)
    assert upload.call_args.args[1].getpixel((2, 2))[3] == 0
    assert upload.call_args.args[1].getpixel((512, 76)) == (*render.hud.SHELL[:3], round(255 * 0.85))
    app.settings.set('panel_bg_alpha', 0)
    prepare_panel(panel)
    texture = upload.call_args.args[1]
    for xy in ((2, 2), (30, 60), (16, 140), (30, 282), (700, 350)):
        assert texture.getpixel(xy)[3] == 0
    assert {render.hud.WHITE, (8, 12, 18, 230)} <= colors_in(texture, (32, 80, 800, 270))
    assert render.hud.AMBER in colors_in(texture, (32, render.OWN_BODY_Y, 800, 589))
    x0, y0, x1, _ = render.UNIFIED_BUTTONS['confirm']
    confirm_fill = (x0 + 16, y0 + 23)
    assert texture.getpixel(confirm_fill)[3] == texture.getpixel(((x0 + x1) // 2, y0))[3] == 255

    for button in ('clear', 'lock', 'hide'):
        x0, y0, x1, y1 = render.UNIFIED_BUTTONS[button]
        assert texture.getchannel('A').crop((x0, y0, x1 + 1, y1 + 1)).getbbox() is None
        sample = aim_panel(panel, button)
        panel.interact(sample, panel.hits(sample, (), {}))
        panel.frame()
        hover = [call.args[1] for call in upload.call_args_list if call.args[0] == 'test.unified'][-1]
        assert hover.getpixel((x0 + 15, y0 + 12))[3] == round(255 * 0.85)
        assert hover.getpixel(confirm_fill)[3] == 255


@pytest.mark.parametrize('mount', ('space', 'left_wrist', 'right_wrist'))
def test_hide_button_collapses_and_restores_in_place(panel_app, mount):
    app, upload = panel_app
    panel = app.unified
    app.settings.set_many({'mount': mount, 'gaze_only': False, 'panel_bg_alpha': 0.0})
    frame = InputFrame(np.eye(4), wrists={side: np.eye(4) for side in ('left', 'right')})
    prepare_panel(panel, frame)
    base = panel.anchor_plane
    handle = panel.content.handle
    for trigger in (False, True, False):
        point = aim_panel(panel, 'hide', trigger=trigger)
        hit = panel.hits(point, (), {})['right']
        assert hit[2:4] == ('hide', ('panel_collapsed', True))
        panel.interact(point, {'right': hit})
        panel.frame()
    assert panel.collapsed and app.settings.get('overlay_visible')
    assert panel.held_side is panel._pointer is panel._drag is None and not panel.cursor.visible
    assert all(state == (None, None) for state in panel._previous.values())
    assert panel.anchor_plane is base
    x0, y0, x1, y1 = render.UNIFIED_BUTTONS['hide']
    w, h = render.UNIFIED_SIZE
    assert np.allclose(panel.plane.transform[:3, 3], base.local_to_world(((x0 + x1) / (2*w), (y0 + y1) / (2*h))))
    assert np.allclose(panel.plane.transform[:3, :3], base.transform[:3, :3])
    assert panel.content._texture_size == render.UNIFIED_RESTORE_SIZE
    assert panel.content.handle == handle
    empty = aim_panel(panel, 'confirm')
    assert panel.hits(empty, (), {}) == {}
    from vr_overlay.spatial_overlay import arbitrate_world
    assert 'right' not in arbitrate_world(empty, 0, panel, None, result_distances={'right': 0.8})

    def texture():
        return [call.args[1] for call in upload.call_args_list if call.args[0] == 'test.unified'][-1]

    normal = texture()
    for trigger in (False, True):
        point = aim_panel(panel, 'hide', trigger=trigger)
        panel.interact(point, panel.hits(point, (), {}))
    panel.interact(empty, panel.hits(empty, (), {}))
    assert panel.collapsed and panel.held_side is None
    for trigger, grip in ((False, True), (True, True), (False, False)):
        point = aim_panel(panel, 'hide', trigger=trigger, grip=grip)
        hit = panel.hits(point, (), {})['right']
        assert hit[2:] == ('restore', ('panel_collapsed', False), False)
        panel.interact(point, {'right': hit})
        panel.frame()
        assert panel._drag is None
        if grip:
            assert panel.collapsed and panel.cursor.visible
            assert texture().getpixel((30, 35))[3] > normal.getpixel((30, 35))[3]
    assert not panel.collapsed and panel.plane is base
    assert panel.held_side is panel._pointer is None and not panel.cursor.visible
    assert panel.content._texture_size == render.UNIFIED_SIZE and panel.content.handle == handle
    assert 'collapsed' not in app.settings.data


def test_restore_texture_switches_on_d3d11_failure_and_reuses_raw_cache(panel_app):
    app, _ = panel_app
    panel = app.unified
    app.overlay = panel.content.overlay
    app.spatial = None
    app._uploaded, app._upload_retry_at, app._vr_textures = {}, {}, {}
    app._d3d = Mock()
    app._d3d.update.return_value = 1
    panel.content.upload = app._upload
    prepare_panel(panel)
    handle = panel.content.handle
    app.overlay.setOverlayTexture.assert_called_once()
    app.overlay.setOverlayRaw.assert_not_called()

    d3d = app._d3d
    d3d.update.side_effect = RuntimeError('test upload failure')
    panel.set_collapsed(True)
    panel.frame()
    d3d.close.assert_called_once()
    assert app.overlay.setOverlayRaw.call_args.args[2:4] == render.UNIFIED_RESTORE_SIZE
    panel.frame()
    assert app.overlay.setOverlayRaw.call_count == 1
    panel.set_collapsed(False)
    panel.frame()
    assert app.overlay.setOverlayRaw.call_args.args[2:4] == render.UNIFIED_SIZE
    assert app.overlay.setOverlayRaw.call_count == 2 and panel.content.handle == handle


def test_world_loop_polls_at_60_hz_and_refreshes_history_on_version_change(monkeypatch):
    from vr_overlay import main as overlay_main

    app = OverlayApp.__new__(OverlayApp)
    clock = SimpleNamespace(now=0.0)
    sleep = Mock(side_effect=lambda interval: setattr(clock, 'now', clock.now + interval))
    monkeypatch.setattr(overlay_main, 'time', SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    app.poll_events = Mock(side_effect=[True] * 13 + [False])
    app.overlay = Mock()
    app.overlay.isDashboardVisible.side_effect = [False] * 8 + [True] * 5
    app.link = SimpleNamespace(version=0)
    app._history_version = -1
    app._world_frame = Mock()

    def apply_link_commands():
        if app.poll_events.call_count in (3, 8):
            app.link.version += 1

    app.apply_link_commands = apply_link_commands
    app.update_history = Mock(side_effect=lambda: setattr(app, '_history_version', app.link.version))
    app.run()
    assert app._world_frame.call_count == sleep.call_count == 13
    assert all(entry.args[0] == pytest.approx(1 / 60) for entry in sleep.call_args_list)
    assert [args.args[1] for args in app._world_frame.call_args_list] == pytest.approx(np.arange(13) / 60)
    assert [args.args[0] for args in app._world_frame.call_args_list] == [False] * 8 + [True] * 5
    assert app.update_history.call_count == 3


def test_settings_ray_redraws_on_hover_change_and_switches_on_release(panel_app):
    app, upload = panel_app
    panel = app.unified
    panel.hover_texture = lambda: True
    prepare_panel(panel)

    def content_uploads():
        return sum(entry.args[0] == 'test.unified' for entry in upload.call_args_list)

    assert content_uploads() == 1
    for trigger in (False, False, True, False):
        point = aim_panel(panel, 'settings', trigger=trigger)
        panel.interact(point, panel.hits(point, (), {}))
        panel.frame()
        assert content_uploads() == 2
        assert panel._view['mode'] == 'subtitles'
    assert panel.settings_open
    prepare_panel(panel)
    assert content_uploads() == 3 and panel._view['mode'] == 'settings'


@pytest.mark.parametrize('lang', STRINGS)
def test_restore_button_is_legible_at_zero_background_alpha(lang):
    normal = render.render_unified_restore_button(lang, panel_bg_alpha=0.0)
    hover = render.render_unified_restore_button(lang, hover=True, panel_bg_alpha=0.0)
    assert normal.size == hover.size == render.UNIFIED_RESTORE_SIZE
    assert normal.getpixel((0, 0))[3] == hover.getpixel((0, 0))[3] == 0
    assert hover.getpixel((30, 35))[3] > normal.getpixel((30, 35))[3]
    assert {render.hud.STROKE, render.hud.WHITE, render.hud.MINT} <= colors_in(
        normal, (10, 12, normal.width - 10, normal.height - 12))


@pytest.mark.parametrize('follow_head', (False, True))
def test_collapsed_space_button_tracks_standing_origin_and_optional_head_height(panel_app, follow_head):
    app, _ = panel_app
    panel = app.unified
    app.settings.set('space_follow_head_y', follow_head)
    unshifted = InputFrame(np.eye(4), standing_from_raw=np.eye(4))
    prepare_panel(panel, unshifted)
    panel.set_collapsed(True)
    base, button = panel.anchor_plane.transform.copy(), panel.plane.transform.copy()

    standing = np.eye(4)
    standing[1, 3] = 0.27
    prepare_panel(panel, InputFrame(standing, standing_from_raw=standing))
    np.testing.assert_allclose(panel.anchor_plane.transform, standing @ base, atol=1e-12)
    np.testing.assert_allclose(panel.plane.transform, standing @ button, atol=1e-12)

    head = standing.copy()
    head[1, 3] += 0.16
    prepare_panel(panel, InputFrame(head, standing_from_raw=standing))
    extra_y = 0.04 if follow_head else 0.0
    assert panel.anchor_plane.transform[1, 3] == pytest.approx(base[1, 3] + 0.27 + extra_y)
    assert panel.plane.transform[1, 3] == pytest.approx(button[1, 3] + 0.27 + extra_y)
    assert panel.collapsed


@pytest.mark.parametrize('side', ('left', 'right'))
def test_collapsed_wrist_obeys_tracking_and_gaze(panel_app, side):
    app, _ = panel_app
    panel = app.unified
    app.settings.set('mount', side + '_wrist')
    world = np.eye(4)
    world[2, 3] = -0.3
    wrist_inverse = np.linalg.inv(wrist_transform(side, app.settings))
    frame = InputFrame(np.eye(4), wrists={side: world @ wrist_inverse})
    panel.set_collapsed(True)
    prepare_panel(panel, frame)
    assert panel.content.visible and panel.collapsed
    prepare_panel(panel, replace(frame, wrists={}))
    assert not panel.content.visible and panel.anchor_plane is None
    world[:3, :3] = axis_rotation('y', 180)
    prepare_panel(panel, replace(frame, wrists={side: world @ wrist_inverse}))
    assert panel.plane is None and not panel.content.visible and panel.collapsed
    prepare_panel(panel, frame)
    assert panel.content.visible and panel.collapsed


def test_wrist_commands_hide_both_forms_and_reopen_full(panel_app):
    app, _ = panel_app
    panel = app.unified
    prepare_panel(panel)
    for collapsed in (False, True):
        panel.set_collapsed(collapsed)
        point = aim_panel(panel, 'hide')
        panel.interact(point, panel.hits(point, (), {}))
        panel.frame()
        assert panel.content.visible and panel.cursor.visible
        app.link.pop_commands.return_value = [{'kind': 'wrist', 'side': 'both', 'content': 'off'}]
        app.apply_link_commands()
        assert not app.settings.get('overlay_visible') and not panel.collapsed
        assert panel.plane is None and not panel.content.visible and not panel.cursor.visible
        prepare_panel(panel)
        assert not panel.content.visible
        app.link.pop_commands.return_value = [{'kind': 'wrist', 'side': 'both', 'content': 'others'}]
        app.apply_link_commands()
        prepare_panel(panel)
        assert app.settings.get('overlay_visible') and panel.plane is panel.anchor_plane
        assert panel.content.visible and not panel.cursor.visible
        assert panel.content._texture_size == render.UNIFIED_SIZE


def test_all_secondary_controls_fade_including_pagers():
    long_text = 'Translation goes here. ' * 200
    payload = dict(PANEL_PAYLOAD, _upper_page=1,
                   others={'lines': [{'original': 'Exit', 'translated': long_text}]},
                   self=dict(PANEL_PAYLOAD['self'], pending=long_text, confirm_status='send_failed'))
    view = render.unified_view(payload, 'en', 1.0, 0, 1, mount='space', space_locked=True, bg_alpha=0)
    assert set(render.UNIFIED_BUTTONS) <= set(view['buttons'])
    for left, right in combinations(render.UNIFIED_BUTTONS.values(), 2):
        assert not boxes_overlap(left, right)
    texture = render.render_unified(view)
    assert render.hud.CORAL in colors_in(texture, (32, 756, 800, 794))
    for key, (x0, y0, x1, y1) in render.UNIFIED_BUTTONS.items():
        if key == 'confirm':
            continue
        assert texture.getchannel('A').crop((x0, y0, x1 + 1, y1 + 1)).getbbox() is None
        assert render.render_unified(view, key).getpixel((x0 + 13, y0 + 9))[3] == round(255 * 0.85)


@pytest.mark.parametrize('lang', ('zh-CN', 'en', 'ja', 'ko'))
def test_unified_top_buttons_fit_localized_labels(lang):
    for button, keys in {
        'lock': ('unified.lock', 'unified.locked'),
        'hide': ('unified.hidePanel',),
        'settings': ('unified.settings',),
    }.items():
        x0, _, x1, _ = render.UNIFIED_BUTTONS[button]
        for key in keys:
            assert render.text_width(STRINGS[lang][key], 24, True) <= x1 - x0 - 12


def test_transparent_diff_stays_opaque_and_outline_switches_at_threshold():
    correction = {'status': 'applied', 'diff': [
        {'op': 'equal', 'text': 'Walk to '}, {'op': 'delete', 'text': 'Room B'},
        {'op': 'insert', 'text': 'Room A'},
    ]}
    payload = dict(PANEL_PAYLOAD, self=dict(PANEL_PAYLOAD['self'], pending='Walk to Room A',
                                           pending_correction=correction))
    view = render.unified_view(payload, 'en', 1.0, 0, 0, bg_alpha=0)
    own_body = (32, render.OWN_BODY_Y, 800, 595)
    colors = colors_in(render.render_unified(view), own_body)
    assert {render.hud.AMBER, render.hud.CORAL, render.hud.WHITE, (8, 12, 18, 230)} <= colors
    view['bg_alpha'] = 0.55
    texture = render.render_unified(view)
    assert (8, 12, 18, 230) not in colors_in(texture, own_body)
    assert texture.getpixel((2, 2))[3] == 0
    assert texture.getpixel((512, 76))[3] == round(255 * 0.55)


@pytest.mark.parametrize('lang', ('zh-CN', 'en', 'ja', 'ko'))
@pytest.mark.parametrize('mount', ('space', 'left_wrist', 'right_wrist'))
def test_settings_adjust_groups_and_localized_labels(panel_app, mount, lang):
    app, _ = panel_app
    settings = app.settings
    settings.set_many({'mount': mount, 'ui_language': lang})
    if mount == 'space':
        expected = [('space_x', 'space_y', 'space_z'), ('space_pitch', 'space_yaw', 'space_roll')]
    else:
        expected = [('wrist_offset_y', 'wrist_offset_x', 'wrist_offset_z'), ('wrist_along', 'wrist_up', 'wrist_out'),
                    ('wrist_roll', 'wrist_pitch', 'wrist_yaw', 'wrist_spin')]
    expected.append(('ray_pitch_offset',))
    expected.append(('spatial_offset_x', 'spatial_offset_y'))
    groups = render.adjust_groups(mount)
    assert len(groups) == len(expected)
    labels = {'unified.lock', 'unified.locked', 'btn.resetPose',
              'card.spaceAdjust.hint', 'card.wristAdjust.hint',
              'adj.followHead.on', 'adj.followHead.off'}
    for heading, rows in groups:
        labels.add(heading)
        labels.update(label for _, label, *_ in rows)
    assert all(STRINGS[lang].get(key) and translator(lang)(key) != key for key in labels)

    for group_index, keys in enumerate(expected):
        view = render.unified_view({}, lang, 1, 0, 0, settings_open=True, settings_tab='pose',
                                   settings_data=settings.data, adjust_group=group_index)
        actions = [hit[-1] for hit in view['hits'] if hit[-1] is not None]
        ordered_keys = tuple(dict.fromkeys(action[1] for action in actions if action[0] == 'adjust'))
        assert ordered_keys == keys
        for key in keys:
            steps = [action[2] for action in actions if action[:2] == ('adjust', key)]
            assert len(steps) == 4 and steps == sorted(steps) and steps[0] == -steps[-1] < steps[1] < 0
            if key == 'ray_pitch_offset':
                assert steps == [-10, -2, 2, 10]
                app.on_action(('adjust', key, 2))
                assert settings.get(key) == -16
        assert (('adjust_group', -1) in actions) == (group_index > 0)
        assert (('adjust_group', 1) in actions) == (group_index < len(expected) - 1)
        app.unified.adjust_group = group_index
        app.on_action(('adjust_group', 1))
        assert app.unified.adjust_group == min(group_index + 1, len(expected) - 1)

    view = render.unified_view({}, lang, 1, 0, 0, settings_open=True, settings_tab='overlay',
                               settings_data=settings.data)
    actions = {hit[-1] for hit in view['hits']}
    assert ('reset_pose',) in actions
    assert (('lock',) in actions) == (mount == 'space')
    assert (('toggle', 'space_follow_head_y') in actions) == (mount == 'space')
    if mount == 'space':
        app.on_action(('lock',))
        assert settings.get('space_locked') is True
