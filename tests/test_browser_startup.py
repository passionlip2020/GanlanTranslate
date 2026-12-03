"""Exercise desktop startup and the VR client request against the Flask API."""

import json
import shutil
import subprocess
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
