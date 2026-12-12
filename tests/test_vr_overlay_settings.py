from itertools import combinations
import json
import subprocess
import sys
import time
from unittest.mock import Mock, call

import numpy as np
import openvr
import pytest

import config
import vr_bridge
from ui import app as web
from vr_overlay import main, render, settings as vr_settings
from vr_overlay.link import MainLink
from vr_overlay.settings import DEFAULTS, MOUNTS, Settings
from vr_overlay.spatial_input import HandInput, InputFrame
from vr_overlay.strings import UI_LANGUAGES
from vr_overlay.unified_overlay import UnifiedOverlay


def test_overlay_lifecycle_creates_only_world_surfaces_and_handles_quit(monkeypatch, tmp_path):
    overlay = Mock(createOverlay=Mock(side_effect=lambda key, _: key))
    system, apps = Mock(), Mock()
    monkeypatch.setattr(main.openvr, 'VROverlay', lambda: overlay)
    monkeypatch.setattr(main.openvr, 'VRSystem', lambda: system)
    monkeypatch.setattr(main.openvr, 'VRApplications', lambda: apps)
    monkeypatch.setattr(main.openvr, 'VRInput', Mock())
    monkeypatch.setattr(main.openvr, 'VRCompositor', Mock())
    monkeypatch.setattr(main, 'SteamVRInput', Mock())
    monkeypatch.setattr(main, 'SpatialCapture', Mock())
    monkeypatch.setattr(main, 'SpatialOverlayController', Mock())
    monkeypatch.setattr(main, 'MANIFEST_PATH', tmp_path / 'ganlan_vr.vrmanifest')
    settings = Settings(None)
    settings.set_many({'texture_upload': 'raw', 'mount': 'space'})
    app = main.OverlayApp(Mock(), settings)
    try:
        main.register_with_steamvr()
        entry, = json.loads(main.MANIFEST_PATH.read_text(encoding='utf-8'))['applications']
        assert entry['is_dashboard_overlay'] is True
        apps.setApplicationAutoLaunch.assert_called_once_with(main.APP_KEY, True)

        app.unified.prepare(InputFrame(np.eye(4)), {}, visible=True, ui_lang='en',
                            version=0, scroll=0, dashboard=False, capturing=False)
        app.unified.frame()
        overlay.createOverlay.assert_called_once_with(main.APP_KEY + '.unified', main.APP_KEY + '.unified')
        handle = main.APP_KEY + '.unified'
        overlay.setOverlayInputMethod.assert_called_once_with(handle, openvr.VROverlayInputMethod_None)
        overlay.setOverlayFlag.assert_any_call(handle, openvr.VROverlayFlags_MakeOverlaysInteractiveIfVisible, False)
        overlay.createDashboardOverlay.assert_not_called()
        assert not any(name.startswith('dash') for name in vars(app))

        def receive_quit(event):
            event.eventType = openvr.VREvent_Quit
            return True

        system.pollNextEvent.side_effect = receive_quit
        assert app.poll_events() is False
        system.acknowledgeQuit_Exiting.assert_called_once_with()
        overlay.pollNextOverlayEvent.assert_not_called()
    finally:
        app.close()
    overlay.destroyOverlay.assert_called_once_with(main.APP_KEY + '.unified')


@pytest.mark.parametrize('failure', ['openvr', 'overlay', None])
def test_main_reports_ready_only_after_successful_vr_initialization(monkeypatch, failure):
    lifecycle = Mock()
    link = lifecycle.link
    app = lifecycle.app
    app.settings = Settings(None)
    monkeypatch.setattr(main, 'setup_logging', Mock())
    monkeypatch.setattr(main, 'register_with_steamvr', Mock())
    monkeypatch.setattr(main, 'Settings', lambda: app.settings)
    monkeypatch.setattr(main, 'MainLink', lambda *_: link)
    monkeypatch.setattr(main.openvr, 'init', lifecycle.initialize_openvr)
    monkeypatch.setattr(main.openvr, 'shutdown', Mock())
    monkeypatch.setattr(main, 'OverlayApp', lifecycle.initialize_app)
    lifecycle.initialize_app.return_value = app
    if failure == 'openvr':
        lifecycle.initialize_openvr.side_effect = RuntimeError('init')
        assert main.main([]) == 1
    elif failure == 'overlay':
        lifecycle.initialize_app.side_effect = RuntimeError('init')
        with pytest.raises(RuntimeError, match='init'):
            main.main([])
    else:
        assert main.main([]) == 0
        assert lifecycle.mock_calls[:5] == [
            call.link.start(), call.initialize_openvr(openvr.VRApplication_Overlay),
            call.initialize_app(link, app.settings), call.link.set_ready(0), call.app.run(),
        ]
    if failure:
        link.set_ready.assert_not_called()
    link.stop.assert_called_once_with()


@pytest.fixture
def vr_client(monkeypatch, tmp_path):
    monkeypatch.setattr(config, 'VR_OVERLAY_ENABLED', True)
    monkeypatch.setattr(config, 'DISPLAY_MODE', 'desktop')
    monkeypatch.setattr(config, 'CONFIG_APPLIED_AT_MS', 1)
    monkeypatch.setattr(vr_bridge, '_overlay_seen_at', 0.0)
    monkeypatch.setattr(vr_bridge, '_overlay_info', {})
    monkeypatch.setattr(vr_settings, 'SETTINGS_PATH', tmp_path / 'settings.json')
    monkeypatch.setattr(web, '_vr_commands', [])
    return web.app.test_client()


@pytest.mark.parametrize('legacy', [False, True])
def test_desktop_reset_persists_only_overlay_pose_and_visibility(tmp_path, legacy):
    path = tmp_path / 'vr_overlay' / 'settings.json'
    old = {'left_wrist': 'off', 'right_wrist': 'screen', 'space_x': 0.2, 'space_roll': 38,
           'space_locked': True, 'space_follow_head_y': True, 'wrist_width': 0.24, 'wrist_spin': 80,
           'wrist_alpha': 0.61, 'panel_bg_alpha': 0.7, 'wrist_font_scale': 1.25, 'gaze_only': False,
           'spatial_enabled': False, 'spatial_distance': 2.2, 'keyboard_lang': 'ja', 'future_option': 'keep'}
    if legacy:
        path.parent.mkdir()
        path.write_text(json.dumps(old), encoding='utf-8')
    settings = Settings(path)
    assert settings.get('mount') == ('right_wrist' if legacy else 'left_wrist')
    assert settings.reset_overlay_position() == 1
    assert settings.reset_overlay_position() == 2
    expected = {
        'mount': 'space', 'space_width': 0.56, 'space_x': 0, 'space_y': 0, 'space_z': 0,
        'space_pitch': 0, 'space_yaw': 0, 'space_roll': 0, 'space_locked': False, 'space_follow_head_y': False,
        'wrist_width': 0.12, 'wrist_along': 0.12, 'wrist_out': 0.045, 'wrist_up': -0.01,
        'wrist_offset_x': 0, 'wrist_offset_y': 0, 'wrist_offset_z': 0,
        'wrist_roll': 0, 'wrist_pitch': 0, 'wrist_yaw': 0, 'wrist_spin': 0, 'overlay_visible': True,
    }
    assert json.loads(path.read_text(encoding='utf-8')) == {
        **(old if legacy else {}), **expected, 'overlay_reset_version': 2,
    }
    loaded = Settings(path)
    assert loaded.overlay_reset_version == 2
    assert all(loaded.get(key) == value for key, value in expected.items())


def test_concurrent_vr_adjustments_and_desktop_resets_merge_latest_disk_state(tmp_path):
    path = tmp_path / 'settings.json'
    settings = Settings(path)
    settings.set_many({'mount': 'right_wrist', 'space_width': 0.79, 'overlay_visible': False})
    # Each process keeps its own Settings instance, as the desktop and VR processes do.
    worker = """
import sys
from pathlib import Path
from time import sleep
from vr_overlay.settings import Settings

settings = Settings(sys.argv[1])
gate = Path(sys.argv[2])
gate.with_suffix('.' + sys.argv[3]).touch()
while not gate.exists():
    sleep(0.01)
for _ in range(6):
    settings.adjust('wrist_font_scale', 0.01)
    settings.reset_overlay_position()
"""
    gate = tmp_path / 'start'
    processes = []
    try:
        for index in range(2):
            processes.append(subprocess.Popen(
                [sys.executable, '-c', worker, str(path), str(gate), str(index)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            ))
        deadline = time.monotonic() + 10
        while not all(gate.with_suffix(f'.{index}').is_file() for index in range(2)):
            assert time.monotonic() < deadline, 'VR settings workers did not reach the barrier'
            time.sleep(0.01)
        gate.touch()
        for process in processes:
            stdout, stderr = process.communicate(timeout=15)
            assert process.returncode == 0, stdout + stderr
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.communicate()
    loaded = Settings(path)
    assert loaded.overlay_reset_version == 12
    assert loaded.get('wrist_font_scale') == 1.12
    assert loaded.get('mount') == 'space' and loaded.get('space_width') == 0.56 and loaded.get('overlay_visible')
    assert not list(tmp_path.glob('*.tmp'))


def test_reset_route_rejects_cross_origin_and_reports_replace_failure(vr_client, monkeypatch):
    path = '/api/vr/reset-overlay-position'
    for origin in ('http://example.test', 'https://localhost'):
        response = vr_client.post(path, headers={'Origin': origin})
        assert response.status_code == 403 and response.json['error_code'] == 'forbidden'

    settings = Settings(vr_settings.SETTINGS_PATH)
    settings.set('mount', 'right_wrist')
    before = settings.path.read_bytes()
    replace = Mock(side_effect=PermissionError('file in use'))
    monkeypatch.setattr(vr_settings.os, 'replace', replace)
    response = vr_client.post(path, headers={'Origin': 'http://localhost'})
    assert response.status_code == 500
    assert response.json == {'success': False, 'error_code': 'overlay_reset_write_failed'}
    replace.assert_called_once()
    assert settings.path.read_bytes() == before
    assert not list(settings.path.parent.glob('*.tmp'))
    assert web._vr_payload()['overlay_reset_version'] == 0


def test_reset_status_distinguishes_heartbeat_readiness_and_application(vr_client):
    path = '/api/vr/reset-overlay-position'
    hello = '/api/vr/hello'
    assert vr_client.post(hello, json={'version': '1.1.3', 'applied_reset_version': 1}).status_code == 200
    status = vr_client.get('/api/status').json['vr_overlay']
    assert status['connected'] and not status['ready'] and status['applied_reset_version'] == 0
    assert vr_client.post(path).json == {'success': True, 'status': 'saved', 'overlay_reset_version': 1}

    assert vr_client.post(hello, json={'ready': True}).json['overlay_reset_version'] == 1
    assert vr_client.post(path).json == {'success': True, 'status': 'pending', 'overlay_reset_version': 2}
    assert vr_client.get('/api/status').json['vr_overlay']['applied_reset_version'] == 0
    vr_client.post(hello, json={'ready': True, 'applied_reset_version': 2})
    status = vr_client.get('/api/status').json['vr_overlay']
    assert status['connected'] and status['ready'] and status['applied_reset_version'] == 2

    vr_client.post('/api/vr/overlay-enabled', json={'enabled': False})
    assert vr_client.post(path).json == {'success': True, 'status': 'saved', 'overlay_reset_version': 3}
    response = vr_client.post(hello, json={'ready': True, 'applied_reset_version': 2}).json
    assert not response['vr_overlay_enabled'] and response['overlay_reset_version'] == 3
    vr_client.post('/api/vr/overlay-enabled', json={'enabled': True})
    assert web._vr_payload()['overlay_reset_version'] == 3


def test_reset_hello_recovers_lost_udp_and_orders_late_wrist_commands(vr_client, monkeypatch):
    link = MainLink(udp_port=0)
    app = main.OverlayApp.__new__(main.OverlayApp)
    app.settings, app.link = Settings(vr_settings.SETTINGS_PATH), link
    app.unified = Mock()
    delayed_hello = None

    def request(path, body, **_):
        if delayed_hello is not None:
            return True, delayed_hello
        response = vr_client.post(path, json=body)
        return response.status_code == 200, response.json

    def poll_hello():
        link._stop.clear()
        link._hello_loop()
        link._stop.clear()

    monkeypatch.setattr(link, 'request', request)
    monkeypatch.setattr(link._stop, 'wait', lambda _: link._stop.set())
    try:
        vr_client.post('/api/vr/wrist', json={'side': 'both', 'content': 'off'})
        old = web._vr_payload()
        link._receive_payload(dict(old))
        version = vr_client.post('/api/vr/reset-overlay-position').json['overlay_reset_version']
        # Even before the reset is advertised, a buffered command cannot overwrite the new disk state.
        app.apply_link_commands()
        assert app.settings.get('overlay_visible')
        app.unified.hide_and_cancel.assert_not_called()
        assert not web._vr_payload()['commands']

        poll_hello()
        link._receive_payload(dict(old))
        app.apply_link_commands()
        assert app._pending_reset_version() == version
        assert app.settings.get('mount') == 'space'

        vr_client.post('/api/vr/wrist', json={'side': 'right', 'content': 'self'})
        latest = web._vr_payload()
        link._receive_payload(dict(latest))
        link._receive_payload(dict(latest))
        link._receive_payload(dict(old))
        app.apply_link_commands()
        assert app.settings.get('mount') == 'space'
        assert len(app._wrist_commands) == 1
        assert app.settings.mark_reset_applied(version)
        app.apply_link_commands()
        assert app.settings.get('mount') == 'right_wrist' and app.settings.get('overlay_visible')
        assert Settings(app.settings.path).applied_reset_version == version

        link.set_ready(0)
        link.acknowledge_reset(version)
        poll_hello()
        assert vr_client.get('/api/status').json['vr_overlay']['applied_reset_version'] == version
        delayed_hello = vr_client.post('/api/vr/hello', json={'ready': True, 'applied_reset_version': version}).json

        next_version = vr_client.post('/api/vr/reset-overlay-position').json['overlay_reset_version']
        link._receive_payload(web._vr_payload())
        poll_hello()
        link._receive_payload(dict(latest))
        app.apply_link_commands()
        assert app._pending_reset_version() == next_version
        assert app.settings.get('mount') == 'space' and not app._wrist_commands
    finally:
        link.stop()


def test_vr_enablement_snapshots_and_legacy_desktop_panel_opt_in(vr_client, monkeypatch):
    close = Mock(return_value=2)
    monkeypatch.setattr('panel_launcher.close_all_panels', close)
    path = '/api/vr/overlay-enabled'
    assert vr_client.get(path).json == {'success': True, 'enabled': True, 'config_applied_at_ms': 1}
    for invalid in (None, [], {}, {'enabled': 1}, {'enabled': 'false'}):
        assert vr_client.post(path, json=invalid).status_code == 400
    for enabled in (False, True):
        before = vr_client.get(path).json['config_applied_at_ms']
        result = vr_client.post(path, json={'enabled': enabled}).json
        assert result['success'] is True and result['enabled'] is enabled
        assert result['config_applied_at_ms'] > before
        assert vr_client.get(path).json == result
        for state in (web._vr_payload(), web.get_config_dict(),
                      vr_client.post('/api/vr/hello', json={}).json,
                      vr_client.get('/api/vr/status').json, vr_client.get('/api/status').json):
            assert state['vr_overlay_enabled'] is enabled
        assert config.DISPLAY_MODE == 'desktop'
        close.assert_not_called()
    for body in ({'mode': 'vr'}, {'mode': 'vr', 'close_panels': False},
                 {'mode': 'vr', 'close_panels': 'true'}, {'mode': 'desktop', 'close_panels': True}):
        assert vr_client.post('/api/display-mode', json=body).json['closed_panels'] == 0
    close.assert_not_called()
    result = vr_client.post('/api/display-mode', json={'mode': 'vr', 'close_panels': True}).json
    assert result['mode'] == 'vr' and result['closed_panels'] == 2
    close.assert_called_once_with()
    assert config.VR_OVERLAY_ENABLED is True


def test_config_update_round_trips_vr_enablement(vr_client):
    original = web._snapshot_runtime_config()
    try:
        assert web.update_config({'vr_overlay_enabled': False})[0]
        assert web.get_config_dict()['vr_overlay_enabled'] is False
        assert web.update_config({'display': {'mode': 'vr'}})[0]
        assert web.get_config_dict()['vr_overlay_enabled'] is False
        assert not web.update_config({'vr_overlay_enabled': 'true'})[0]
        assert web.update_config({'vr_overlay_enabled': True})[0]
        assert vr_client.get('/api/vr/overlay-enabled').json['enabled'] is True
    finally:
        web._restore_runtime_config(original)


def test_bridge_sends_for_both_display_modes_only_while_vr_is_enabled(monkeypatch):
    assert config.VR_OVERLAY_ENABLED is True
    socket = Mock()
    monkeypatch.setattr(vr_bridge.socket, 'socket', lambda *_: socket)
    monkeypatch.setattr(config, 'DISPLAY_MODE', 'desktop')
    monkeypatch.setattr(config, 'VR_OVERLAY_ENABLED', True)
    provider = Mock(side_effect=lambda: {'display_mode': config.DISPLAY_MODE})
    bridge = vr_bridge.VRBridge(provider)
    states = iter([('desktop', True), ('vr', False), ('vr', True)])

    def step(_):
        state = next(states, None)
        if state is None:
            bridge._stop.set()
        else:
            config.DISPLAY_MODE, config.VR_OVERLAY_ENABLED = state

    monkeypatch.setattr(bridge._wake, 'wait', step)
    bridge._run()
    assert provider.call_count == 2
    assert [json.loads(entry.args[0]) for entry in socket.sendto.call_args_list] == [
        {'display_mode': 'desktop'}, {'display_mode': 'vr'},
    ]


def test_link_uses_live_hello_without_udp_and_ignores_older_enablement(vr_client, monkeypatch):
    link = MainLink(udp_port=0)

    def request(path, body, **_):
        response = vr_client.post(path, json=body)
        return response.status_code == 200, response.json

    monkeypatch.setattr(link, 'request', request)
    monkeypatch.setattr(link._stop, 'wait', lambda _: link._stop.set())

    def hello():
        link._stop.clear()
        link._hello_loop()

    try:
        assert link.vr_overlay_enabled is True and not link.vr_mode
        hello()
        assert link.display_mode == 'desktop' and link.vr_mode
        link._receive_payload(web._vr_payload())
        old_datagram = web._vr_payload()
        vr_client.post('/api/vr/overlay-enabled', json={'enabled': False})
        hello()
        assert link.connected and not link.vr_mode
        link._receive_payload(old_datagram)
        assert not link.vr_mode
        vr_client.post('/api/vr/overlay-enabled', json={'enabled': True})
        link._receive_payload(web._vr_payload())
        assert link.vr_mode
        link.hello_ok_at = 0
        assert not link.vr_mode
    finally:
        link.stop()


def test_settings_link_queues_posts_and_echoes_confirmed_values(monkeypatch):
    link = MainLink(udp_port=0)
    link.hello_ok_at = time.time()
    link._receive_payload({'toggles': {'self': True, 'others': True, 'screenshot': True}})

    def request(path, body, **_):
        if path == '/api/vrchat/mic-setting':
            link._stop.set()
        return True, body

    post = Mock(side_effect=request)
    monkeypatch.setattr(link, 'request', post)
    try:
        link.set_toggles(self=False, others=False)
        link.set_toggles(others=False, self=False)
        link.set_sync_vrc_mic(True)
        assert link.busy == {'toggles:others,self', 'mic-sync'}
        assert link._self_actions.empty()
        link._action_loop()
        assert post.call_args_list == [
            call('/api/toggles', {'self': False, 'others': False}, timeout=90.0),
            call('/api/vrchat/mic-setting', {'sync_vrc_mic_state': True}, timeout=90.0),
        ]
        snapshot = link.snapshot()
        assert snapshot['toggles'] == {'self': False, 'others': False, 'screenshot': True}
        assert snapshot['sync_vrc_mic_state'] is True and not link.busy
    finally:
        link.stop()


def check_hits(view):
    hits = view['hits']
    for x0, y0, x1, y1, key, action in hits:
        assert 0 <= x0 < x1 <= render.UNIFIED_SIZE[0]
        assert 0 <= y0 < y1 <= render.UNIFIED_SIZE[1]
        if action != ('close_menu',):
            layer = view.get('popup') or view
            assert layer['buttons'][key][1] == action
            assert layer['button_boxes'][key] == (x0, y0, x1, y1)
    for a, b in combinations(hits, 2):
        assert max(a[0], b[0]) >= min(a[2], b[2]) or max(a[1], b[1]) >= min(a[3], b[3])
    return {hit[-1] for hit in hits if hit[-1] is not None}


@pytest.mark.parametrize('language', [code for code, _ in UI_LANGUAGES])
def test_settings_tabs_and_modal_hit_geometry(language):
    def layout(tab, **kwargs):
        return render.unified_view({}, language, 1, 0, 0, settings_open=True, settings_tab=tab, **kwargs)

    check_hits(render.unified_view({}, language, 1, 0, 0))
    for tab in render.SETTINGS_TABS:
        view = layout(tab)
        assert view['mode'] == 'settings' and view['settings_tab'] == tab
        assert {('settings_tab', tab) for tab in render.SETTINGS_TABS} <= check_hits(view)
        image = render.render_unified(view)
        assert image.mode == 'RGBA' and image.size == render.UNIFIED_SIZE

    for menu, codes in [*((('lang', lane), render.LANGUAGES) for lane in ('self', 'others', 'spatial')),
                        (('ui_lang',), UI_LANGUAGES)]:
        tab = 'pose' if menu == ('ui_lang',) else 'translate'
        view = layout(tab, settings_menu=menu)
        assert check_hits(view) == {('close_menu',), *[(*menu, code) for code, _ in codes]}
        assert [hit[-1][0] for hit in view['hits'][:len(codes)]] == [menu[0]] * len(codes)
        assert sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1, *_ in view['hits']) == np.prod(render.UNIFIED_SIZE)
        assert render.render_unified(view, 'pick_' + codes[0][0]).size == render.UNIFIED_SIZE

    for mount in MOUNTS:
        settings = dict(DEFAULTS, mount=mount)
        actions = check_hits(layout('overlay', settings_data=settings))
        width = 'space_width' if mount == 'space' else 'wrist_width'
        assert {action[1] for action in actions if action[0] == 'adjust'} == {
            width, 'panel_bg_alpha', 'wrist_alpha', 'wrist_font_scale',
        }
        for index, (_, rows) in enumerate(render.adjust_groups(mount)):
            actions = check_hits(layout('pose', settings_data=settings, adjust_group=index))
            assert {action for action in actions if action[0] == 'adjust'} == {
                ('adjust', key, step)
                for key, _, fine, coarse, _, _ in rows for step in (-coarse, -fine, fine, coarse)
            }


def test_controller_rays_dispatch_all_settings_and_restore(tmp_path):
    app = main.OverlayApp.__new__(main.OverlayApp)
    app.settings, app.link, app.spatial = Settings(tmp_path / 'settings.json'), Mock(), None
    app.settings.set_many({'mount': 'space', 'gaze_only': False, 'ray_pitch_offset': 0})
    state = {'toggles': {'self': True, 'others': False, 'screenshot': True}, 'sync_vrc_mic_state': False,
             'self_confirm_mode': True, 'self_confirm_supported': True}
    app.link.snapshot.return_value = state
    link_state = {'connected': True, 'busy': set()}
    overlay = Mock(createOverlay=Mock(side_effect=lambda key, _: key))
    dispatch = Mock(side_effect=app.on_action)
    world = app.unified = UnifiedOverlay(app.settings, overlay, Mock(return_value=True), lambda *_: np.eye(4),
                                         dispatch, prefix='settings', hover_texture=lambda: False)
    head, wrist = np.eye(4), np.eye(4)
    wrist[2, 3] = -0.4
    wrists = dict.fromkeys(('left', 'right'), wrist)

    def prepare():
        world.prepare(InputFrame(head, wrists=wrists), state, visible=True,
                      ui_lang=app.settings.get('ui_language') or 'en', version=0, scroll=0, dashboard=False,
                      capturing=False, link_state=link_state)
        world.frame()

    def click(action, *, restore=False, button=None):
        prepare()
        if restore:
            uv = (0.5, 0.5)
        else:
            x0, y0, x1, y1, *_ = next(
                hit for hit in world._view['hits'] if (hit[-1] == action if button is None else hit[-2] == button)
            )
            uv = ((x0 + x1) / (2 * render.UNIFIED_SIZE[0]), (y0 + y1) / (2 * render.UNIFIED_SIZE[1]))
        transform = world.plane.transform.copy()
        transform[:3, 3] = world.plane.local_to_world(uv) + transform[:3, 2] * 0.25
        dispatched = dispatch.call_count
        for trigger in (False, True, False):
            sample = InputFrame(head, {'right': HandInput(transform, trigger, False)}, wrists=wrists)
            hit = world.hits(sample, (), {})
            assert hit['right'][3] == action
            world.interact(sample, hit)
        if action is None:
            assert dispatch.call_count == dispatched
        else:
            dispatch.assert_called_with(action)
        prepare()

    def refresh_and_check_redraw():
        uploads = world.content.upload.call_count
        prepare()
        assert world.content.upload.call_count == uploads + 1

    try:
        prepare()
        assert world._view['mode'] == 'subtitles'
        lanes = ('self', 'others', 'screenshot')
        assert not app.settings.get('header_toggles_locked')
        for lane in lanes:
            click(('toggle_lane', lane), button='header_lane_' + lane)
            app.link.set_toggles.assert_called_with(**{lane: lane == 'others'})
        app.settings.set('spatial_enabled', True)
        link_state['busy'].add('toggles:self')
        refresh_and_check_redraw()
        click(None, button='header_lane_self')
        link_state['busy'].clear()
        state['toggles']['self'] = False
        refresh_and_check_redraw()
        assert world._view['buttons']['header_lane_self'][2] is False
        state['toggles']['self'] = True
        refresh_and_check_redraw()
        assert world._view['buttons']['header_lane_self'][2] is True
        click(('toggle', 'header_toggles_locked'), button='header_lanes_lock')
        assert Settings(app.settings.path).get('header_toggles_locked') is True
        for lane in lanes:
            click(None, button='header_lane_' + lane)
        click(('toggle', 'header_toggles_locked'), button='header_lanes_lock')
        assert Settings(app.settings.path).get('header_toggles_locked') is False

        click(('settings_toggle',))
        assert world._view['mode'] == 'settings' and world._view['settings_tab'] == 'translate'
        for lane in ('self', 'others', 'screenshot'):
            click(('toggle_lane', lane))
            app.link.set_toggles.assert_called_with(**{lane: lane == 'others'})
        assert not app.settings.get('spatial_enabled')
        click(('toggle_vrc_mic_sync',))
        app.link.set_sync_vrc_mic.assert_called_once_with(True)
        click(('confirm_mode', False))
        app.link.self_confirm_mode.assert_called_once_with(False)
        click(('spatial_ocr_provider', 'local'))
        app.link.set_spatial_ocr_provider.assert_called_once_with('local')
        for lane in ('self', 'others', 'spatial'):
            click(('menu', ('lang', lane)))
            assert world.settings_menu == ('lang', lane)
            click(('lang', lane, 'ko'))
            app.link.set_language.assert_called_with(lane, 'ko')
            assert world.settings_menu is None and world._view['popup'] is None
        click(('menu', ('lang', 'self')))
        click(('close_menu',))
        assert world.settings_menu is None
        click(('settings_tab', 'overlay'))
        click(('lock',))
        assert app.settings.get('space_locked')
        click(('toggle', 'space_follow_head_y'))
        assert app.settings.get('space_follow_head_y')
        click(('adjust', 'space_width', 0.05))
        assert app.settings.get('space_width') == pytest.approx(DEFAULTS['space_width'] + 0.05)
        click(('reset_pose',))
        assert app.settings.get('space_width') == DEFAULTS['space_width']
        click(('mount', 'left_wrist'))
        click(('toggle', 'gaze_only'))
        assert app.settings.get('gaze_only')
        app.settings.set('gaze_only', False)
        click(('mount', 'right_wrist'))
        click(('settings_tab', 'pose'))
        click(('adjust_group', 1))
        assert world.adjust_group == 1
        click(('adjust_group', -1))
        click(('adjust', 'wrist_offset_x', 0.02))
        assert app.settings.get('wrist_offset_x') == pytest.approx(0.02)
        for _ in range(len(render.adjust_groups(world.mount)) - 1):
            click(('adjust_group', 1))
        app.settings.set_many({'spatial_offset_x': 0.1, 'spatial_offset_y': -0.2})
        app.spatial = Mock(_offset=(0.3, 0.4))
        click(('reset_spatial_offset',))
        assert app.spatial._offset is None
        disk = Settings(app.settings.path)
        assert disk.get('spatial_offset_x') == disk.get('spatial_offset_y') == 0.0
        click(('menu', ('ui_lang',)))
        click(('ui_lang', 'ja'))
        assert world._view['ui_lang'] == app.settings.get('ui_language') == 'ja'
        click(('settings_toggle',))
        assert world._view['mode'] == 'subtitles'
        click(('settings_toggle',))
        click(('settings_tab', 'overlay'))
        click(('toggle', 'overlay_visible'))
        assert world.collapsed and not app.settings.get('overlay_visible')
        click(('panel_collapsed', False), restore=True)
        assert not world.collapsed and app.settings.get('overlay_visible')
        assert world._view['mode'] == 'subtitles'
        for handle in ('settings.unified', 'settings.cursor'):
            overlay.setOverlayInputMethod.assert_any_call(handle, openvr.VROverlayInputMethod_None)
            overlay.setOverlayFlag.assert_any_call(handle, openvr.VROverlayFlags_MakeOverlaysInteractiveIfVisible, False)
    finally:
        world.close()


@pytest.mark.parametrize('mount,width', [('space', 0.56 * 0.28), ('left_wrist', 0.068)])
def test_restore_pill_catches_near_misses_from_both_sides(mount, width):
    settings = Settings(None)
    settings.set_many({'mount': mount, 'gaze_only': False, 'ray_pitch_offset': 0})
    overlay = Mock(createOverlay=Mock(side_effect=lambda key, _: key))
    dispatch = Mock()
    world = UnifiedOverlay(settings, overlay, Mock(return_value=True), lambda *_: np.eye(4),
                           dispatch, prefix='restore', hover_texture=lambda: False)
    head = np.eye(4)
    wrists = {'left': np.eye(4)}
    world.set_collapsed(True)
    try:
        world.prepare(InputFrame(head, wrists=wrists), {}, visible=True, ui_lang='en', version=0,
                      scroll=0, dashboard=False, capturing=False)
        world.frame()
        assert world.plane.width == pytest.approx(width)
        hit_plane = world._hit_plane()
        assert hit_plane.width == pytest.approx(width * 1.45)
        assert hit_plane.height == pytest.approx(world.plane.height * 2.0)
        for face in (1, -1):
            hand = world.plane.transform.copy()
            hand[:3, 3] = world.plane.local_to_world((1.12, -0.20)) + face * hand[:3, 2] * 0.25
            hand[:3, :3] = hand[:3, :3] @ np.diag((face, 1, face))
            for trigger in (False, True, False):
                frame = InputFrame(head, {'right': HandInput(hand, trigger, False)}, wrists=wrists)
                hits = world.hits(frame, (), {})
                assert hits['right'][0] == pytest.approx(0.25)
                np.testing.assert_allclose(hits['right'][1], (0.96, 0.04))
                assert hits['right'][2:4] == ('restore', ('panel_collapsed', False))
                world.interact(frame, hits)
        assert dispatch.call_args_list == [call(('panel_collapsed', False))] * 2
        world.set_collapsed(False)
        assert world._hit_plane() is world.plane
        assert world.hits(frame, (), {}) == {}
    finally:
        world.close()
