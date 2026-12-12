"""Exercise desktop startup and the VR client request against the Flask API."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

import config
from shared.self_check import loopback_http


ROOT = Path(__file__).resolve().parents[1]
KEY_FIELDS = dict(
    dashscope_api_key='DASHSCOPE_API_KEY',
    llm_api_key='LLM_API_KEY',
    custom_api_key='CUSTOM_API_KEY',
)


def test_status_dots_use_static_halos_and_respect_reduced_motion():
    css = (ROOT / 'ui' / 'static' / 'css' / 'style.css').read_text(encoding='utf-8')
    assert 'gl-pulse' not in css
    for selector in ('.status-dot.running', '.mode-row[data-state="running"] .mode-dot',
                     '.vr-status[data-connected="true"] .vr-status-dot'):
        rules = re.findall(re.escape(selector) + r'\s*[^{}]*\{([^{}]*)\}', css)
        assert any('box-shadow:' in rule for rule in rules)
        assert all('animation' not in rule and 'transition' not in rule for rule in rules)
    assert re.search(r'@media \(prefers-reduced-motion: no-preference\) \{[^{}]*\.hero-bg \{ animation:', css)


@pytest.mark.parametrize('entry', ['run_ui.py', 'run_vr.py', 'runtime_hook_std.py', 'runtime_hook_local_asr.py'])
@pytest.mark.parametrize('override', [None, '2'])
def test_openblas_threads_default_and_override_in_fresh_process(entry, override):
    env = os.environ.copy()
    if override is None:
        env.pop('OPENBLAS_NUM_THREADS', None)
    else:
        env['OPENBLAS_NUM_THREADS'] = override
    child = """
import os
import runpy
import sys

numerical_modules = {'numpy', 'scipy', 'onnxruntime'}
assert numerical_modules.isdisjoint(sys.modules)
runpy.run_path(sys.argv[1])
assert numerical_modules.isdisjoint(sys.modules)
assert os.environ['OPENBLAS_NUM_THREADS'] == sys.argv[2]
import numpy
assert (numpy.eye(2) @ numpy.ones(2)).tolist() == [1.0, 1.0]
"""
    subprocess.run([sys.executable, '-c', child, entry, override or '1'],
                   cwd=ROOT, env=env, check=True, timeout=20)


def test_home_vr_overlay_reset_uses_localized_feedback_and_exact_applied_version(monkeypatch, tmp_path):
    import vr_bridge
    from ui import app as web
    from vr_overlay import settings as vr_settings

    node = shutil.which('node')
    if node is None:
        pytest.skip('Node.js is required to run the desktop JavaScript')
    path = tmp_path / 'settings.json'
    monkeypatch.setattr(vr_settings, 'SETTINGS_PATH', path)
    monkeypatch.setattr(vr_bridge, '_overlay_seen_at', 0.0)
    monkeypatch.setattr(vr_bridge, '_overlay_info', {})
    monkeypatch.setattr(config, 'VR_OVERLAY_ENABLED', True)
    replace = vr_settings._replace_json

    def replace_json(path, data):
        if data['overlay_reset_version'] == 3:
            raise PermissionError('VR settings are read-only')
        replace(path, data)

    monkeypatch.setattr(vr_settings, '_replace_json', replace_json)
    with loopback_http(web.app) as port:
        browser = subprocess.run(
            [node, str(ROOT / 'tests' / 'browser_startup.cjs')],
            input=json.dumps({
                'origin': f'http://127.0.0.1:{port}',
                'saved': {}, 'missingInputs': [], 'resetOverlay': True,
            }),
            cwd=ROOT, capture_output=True, text=True, timeout=20,
        )
    if browser.returncode:
        pytest.fail(browser.stderr.strip() or 'Browser VR overlay reset failed', pytrace=False)
    assert vr_settings.Settings(path).overlay_reset_version == 2


@pytest.mark.parametrize('scenario', ['saved-custom', 'server-config', 'empty-fields', 'bailian', 'custom-realtime'])
def test_browser_startup_syncs_effective_keys_for_vr(monkeypatch, scenario):
    from ui import app as web

    node = shutil.which('node')
    if node is None:
        pytest.skip('Node.js is required to run the desktop JavaScript')

    keys = {field: uuid4().hex for field in KEY_FIELDS}
    previous = {attr: uuid4().hex if scenario == 'empty-fields' else '' for attr in KEY_FIELDS.values()}
    for attr, value in previous.items():
        monkeypatch.setattr(config, attr, value)
    monkeypatch.setattr(config, 'OPENAI_API_KEY', '', raising=False)
    monkeypatch.setattr(config, 'SELF_CONFIRM_BEFORE_SEND', False)
    monkeypatch.setattr(web, '_get_service_lifecycle', lambda: 'stopped')

    mode = 'bailian' if scenario == 'bailian' else 'custom'
    saved = {'ganlan-api-mode': mode}
    missing = []
    expected = dict(previous)
    target = {'saved-custom': 'ko', 'empty-fields': 'ja'}.get(scenario, 'en')
    monkeypatch.setattr(config, 'SPATIAL_TARGET_LANGUAGE', 'en')
    if scenario == 'server-config':
        saved['llm_api_key'] = keys['llm_api_key']
        expected['LLM_API_KEY'] = keys['llm_api_key']
    else:
        local_config = config.get_default_ui_config()
        local_config['api'] = {'mode': mode}
        local_config.pop('spatial')
        if scenario == 'saved-custom':
            local_config['SCREEN_TARGET_LANGUAGE'] = target
        elif scenario == 'empty-fields':
            local_config['screen_translation'] = {'target_language': target}
        else:
            local_config['spatial'] = {'target_language': target}
        if scenario == 'empty-fields':
            missing = ['custom-api-key']
        else:
            saved.update({key: keys[key] for key in KEY_FIELDS if key != 'custom_api_key'})
            local_config['custom_api'] = {'key': keys['custom_api_key']}
            expected = {attr: keys[field] for field, attr in KEY_FIELDS.items()}
            if mode == 'bailian':
                expected['LLM_API_KEY'] = keys['dashscope_api_key']
            if scenario == 'custom-realtime':
                local_config['custom_api'].update(
                    base_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
                    model='qwen-audio-3.1-asr-flash-streaming',
                )
                expected['DASHSCOPE_API_KEY'] = keys['custom_api_key']
        saved['vrchat_translator_config'] = json.dumps(local_config)

    starts = []

    def start_service(modes, *, keep_service_warm=False):
        # Replace the audio/network service boundary. Verify the mode sees the synced credential.
        starts.append((modes, keep_service_warm, config.LLM_API_KEY == expected['LLM_API_KEY']))

    monkeypatch.setattr(web, '_start_service_thread', start_service)
    snapshot = web._snapshot_runtime_config()
    try:
        client = web.app.test_client()
        assert client.get('/api/credentials/status').json['llm']['api_key_set'] is bool(previous['LLM_API_KEY'])
        with loopback_http(web.app) as port:
            browser = subprocess.run(
                [node, str(ROOT / 'tests' / 'browser_startup.cjs')],
                input=json.dumps({
                    'origin': f'http://127.0.0.1:{port}',
                    'saved': saved,
                    'missingInputs': missing,
                    'spatialTarget': target,
                    'expectedAutoBackend': (
                        None if scenario == 'server-config' else
                        'qwen_audio3' if scenario in {'bailian', 'custom-realtime'} else 'custom_stt'
                    ),
                }),
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=20,
            )
        if browser.returncode:
            pytest.fail(browser.stderr.strip() or 'Browser startup process failed', pytrace=False)

        for attr, value in expected.items():
            if getattr(config, attr) != value:
                pytest.fail(f'{attr} differed from the expected runtime credential', pytrace=False)
        if scenario == 'custom-realtime':
            assert config.PREFERRED_ASR_BACKEND == ''
            assert config.resolve_asr_model('') == ('qwen_audio3', None)

        status = client.get('/api/credentials/status')
        assert status.json['llm']['api_key_set'] is True
        response = client.post('/api/modes/start', json={'modes': ['others'], 'api_keys': {}})
        assert response.status_code == 200
        assert response.json['success'] is True
        assert starts == [(['self', 'others'], True, True), (['others'], False, True)]
    finally:
        web._restore_runtime_config(snapshot)


def test_browser_spatial_ocr_legacy_drafts_and_provider_sync(monkeypatch, tmp_path):
    import presets
    import spatial_translation as spatial
    from ui import app as web

    node = shutil.which('node')
    if node is None:
        pytest.skip('Node.js is required to run the desktop JavaScript')
    cloud_key, dashscope_key = uuid4().hex, uuid4().hex
    local = config.get_default_ui_config()
    local.pop('spatial')
    local['screen_translation'] = {
        'target_language': 'ja', 'ocr_base_url': 'https://vision.example/v1', 'ocr_model': 'vision-legacy',
    }
    local['api'] = {'bailian_ocr_model': 'qwen-vl-ocr-latest'}
    saved = {
        'vrchat_translator_config': json.dumps(local),
        'ganlan-asr-provider': 'openai',
        'screen_ocr_api_key': cloud_key,
        'dashscope_api_key': dashscope_key,
        'llm_api_key': uuid4().hex,
    }
    checks = []

    class FakeOcr:
        def __init__(self, settings, _proxy):
            if not settings.key:
                raise spatial.SpatialError('ocr_not_configured', 409)
            self.settings = settings

        def recognize(self, _encoded, width, height, _deadline):
            assert (width, height) == (320, 80)
            self_key = cloud_key if self.settings.model == 'vision-legacy' else dashscope_key
            assert self.settings.key == self_key
            checks.append(self.settings.model)
            return 200, [spatial.OcrItem(spatial.OCR_PROBE_TEXT, ((0, 0), (30, 0), (30, 10), (0, 10)))]

        def close(self):
            pass

    runtime = spatial.SpatialTranslationRuntime(web._config_write_lock)
    monkeypatch.setattr(web, 'spatial_runtime', runtime)
    monkeypatch.setattr(web, '_get_service_lifecycle', lambda: 'stopped')
    monkeypatch.setattr(spatial, 'CloudOcrClient', FakeOcr)
    monkeypatch.setattr(presets, 'get_presets_path', lambda: str(tmp_path / 'presets.json'))
    snapshot = web._snapshot_runtime_config()
    try:
        with loopback_http(web.app) as port:
            result = subprocess.run(
                [node, str(ROOT / 'tests' / 'browser_startup.cjs')],
                input=json.dumps({
                    'origin': f'http://127.0.0.1:{port}', 'saved': saved, 'missingInputs': [],
                    'spatialTarget': 'ja', 'ocrLegacy': True,
                    'ocrOverride': uuid4().hex,
                }),
                cwd=ROOT, capture_output=True, text=True, timeout=20,
            )
        if result.returncode:
            pytest.fail(result.stderr.strip() or 'Browser OCR regression failed', pytrace=False)
        assert checks == ['vision-legacy', 'vision-legacy', 'qwen-vl-ocr', 'vision-legacy']
        assert config.SCREEN_OCR_API_KEY == cloud_key
    finally:
        runtime.close()
        web._restore_runtime_config(snapshot)


def test_browser_bailian_probe_and_mic_switch(monkeypatch):
    import proxy_detector
    import requests
    import ui_locale
    from ui import app as web

    node = shutil.which('node')
    if node is None:
        pytest.skip('Node.js is required to run the desktop JavaScript')

    bailian_key, custom_key = uuid4().hex, uuid4().hex
    probes = []

    def fake_probe(url, *, headers, json, timeout):
        probes.append((url, json['model'], headers.get('Authorization') == f'Bearer {bailian_key}'))
        return SimpleNamespace(status_code=200 if len(probes) == 1 else 401, text='Unauthorized')

    monkeypatch.setattr(requests, 'post', fake_probe)
    monkeypatch.setattr(proxy_detector, 'refresh_system_proxy_env', lambda: None)
    monkeypatch.setattr(ui_locale, 'set_ui_language', lambda _: None)
    with loopback_http(web.app) as port:
        browser = subprocess.run(
            [node, str(ROOT / 'tests' / 'browser_startup.cjs')],
            input=json.dumps({
                'origin': f'http://127.0.0.1:{port}',
                'saved': {'ganlan-api-mode': 'custom'},
                'missingInputs': [],
                'hotSwitch': {'bailianKey': bailian_key, 'customKey': custom_key},
            }),
            cwd=ROOT, capture_output=True, text=True, timeout=20,
        )
    if browser.returncode:
        pytest.fail(browser.stderr.strip() or 'Browser hot-switch regression failed', pytrace=False)

    domestic = 'https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions'
    international = 'https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions'
    assert probes == [(domestic, 'qwen3.7-flash', True)] + [
        (endpoint, 'probe-model', True) for endpoint in (domestic, international)
    ] * 4


@pytest.fixture
def reverse_preference(monkeypatch, tmp_path):
    import vr_bridge
    from ui import app as web

    path = tmp_path / 'reverse_translation.json'
    notifications = []
    monkeypatch.setattr(web, '_reverse_translation_path', lambda: path)
    monkeypatch.setattr(web, '_saved_reverse_translation', None)
    monkeypatch.setattr(config, 'ENABLE_REVERSE_TRANSLATION', False)
    monkeypatch.setattr(config, 'CONFIG_APPLIED_AT_MS', config.CONFIG_APPLIED_AT_MS)
    monkeypatch.setattr(vr_bridge, 'request_update', lambda: notifications.append(config.ENABLE_REVERSE_TRANSLATION))
    return web, path, notifications


def test_reverse_translation_mode_validates_persists_and_publishes(reverse_preference, monkeypatch):
    from vr_overlay import settings

    web, path, notifications = reverse_preference
    client = web.app.test_client()
    endpoint = '/api/reverse-translation/mode'
    assert client.post(endpoint, json={'enabled': True}, headers={'Origin': 'https://example.com'}).status_code == 403
    assert client.post(endpoint, json={'enabled': True}, base_url='http://example.com').status_code == 403
    assert client.post('/api/config', json={'translation': {'enable_reverse_translation': True}},
                       headers={'Origin': 'https://example.com'}).status_code == 403
    assert client.post(endpoint, data='enabled=true').status_code == 415
    for invalid in ({}, {'enabled': 1}, {'enabled': 'true'}, []):
        assert client.post(endpoint, json=invalid).status_code == 400
    assert not path.exists()

    for enabled in (True, False):
        response = client.post(endpoint, json={'enabled': enabled}, headers={'Origin': 'http://localhost'})
        assert response.status_code == 200
        assert response.json == {'success': True, 'enabled': enabled}
        assert json.loads(path.read_text(encoding='utf-8')) == {'enabled': enabled}
        assert web._load_reverse_translation_preference() is enabled
        assert client.get('/api/status').json['reverse_translation_enabled'] is enabled
        for main in (None, SimpleNamespace(subtitles_state={'original': 'live'})):
            monkeypatch.setitem(sys.modules, 'main', main)
            subtitles = client.get('/api/subtitles').json
            assert subtitles['original'] == ('live' if main else '')
            assert subtitles['reverse_translation_enabled'] is enabled
            assert subtitles['show_reverse_translation'] is enabled
        assert web._vr_payload()['reverse_translation_enabled'] is enabled
    assert notifications == [True, False]

    def deny_write(*_):
        raise PermissionError('read-only settings')

    monkeypatch.setattr(settings, '_replace_json', deny_write)
    assert client.post(endpoint, json={'enabled': True}).status_code == 500
    assert config.ENABLE_REVERSE_TRANSLATION is False
    assert web._load_reverse_translation_preference() is False
    assert notifications == [True, False]


def test_browser_reverse_translation_controls(reverse_preference):
    web, path, notifications = reverse_preference
    node = shutil.which('node')
    if node is None:
        pytest.skip('Node.js is required to run the desktop JavaScript')
    assert web.app.test_client().post('/api/reverse-translation/mode', json={'enabled': False}).status_code == 200
    draft = config.get_default_ui_config()
    draft['translation']['enable_reverse_translation'] = True
    with loopback_http(web.app) as port:
        browser = subprocess.run(
            [node, str(ROOT / 'tests' / 'browser_startup.cjs')],
            input=json.dumps({
                'origin': f'http://127.0.0.1:{port}', 'missingInputs': [], 'reverseToggle': True,
                'saved': {'vrchat_translator_config': json.dumps(draft)},
            }),
            cwd=ROOT, capture_output=True, text=True, timeout=20,
        )
    if browser.returncode:
        pytest.fail(browser.stderr.strip(), pytrace=False)
    assert notifications == [False, True, False, True, False, True, False]
    assert json.loads(path.read_text(encoding='utf-8')) == {'enabled': False}


@pytest.mark.parametrize('mode', ['qt', 'browser'])
def test_visibility_pauses_all_automatic_gets_and_restores_once(mode):
    node = shutil.which('node')
    if node is None:
        pytest.skip('Node.js is required to run the desktop JavaScript')
    browser = subprocess.run(
        [node, str(ROOT / 'tests' / 'browser_startup.cjs')],
        input=json.dumps({'polling': mode, 'saved': {}, 'missingInputs': []}),
        cwd=ROOT, capture_output=True, text=True, timeout=10,
    )
    if browser.returncode:
        pytest.fail(browser.stderr.strip(), pytrace=False)
