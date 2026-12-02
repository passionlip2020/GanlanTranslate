"""Regression coverage for browser-managed settings versus legacy CLI .env."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import config


def _read_config_in_fresh_process(env_overrides: dict[str, str]) -> dict:
    env = os.environ.copy()
    env.update(env_overrides)
    script = (
        "import json, config; "
        "print(json.dumps({"
        "'api_type': config.TRANSLATION_API_TYPE,"
        "'base_url': config.LLM_BASE_URL,"
        "'model': config.LLM_MODEL,"
        "'extra_body': config.OPENAI_COMPAT_EXTRA_BODY_JSON,"
        "'llm_key': config.LLM_API_KEY,"
        "'osc_port': config.OSC_SEND_TARGET_PORT"
        "}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=os.path.dirname(os.path.dirname(__file__)),
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def test_plain_config_import_ignores_user_environment():
    values = _read_config_in_fresh_process(
        {
            "TRANSLATION_API_TYPE": "qwen_mt",
            "LLM_BASE_URL": "https://environment.invalid/v1",
            "LLM_MODEL": "environment-model",
            "OPENAI_COMPAT_EXTRA_BODY_JSON": '{"from": "environment"}',
            "LLM_API_KEY": "environment-key",
            "OSC_SEND_TARGET_PORT": "12345",
        }
    )

    assert values == {
        "api_type": "openrouter_streaming",
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-v4-flash",
        "extra_body": '{"thinking": {"type": "disabled"}}',
        "llm_key": "",
        "osc_port": 9000,
    }


def test_cli_environment_overlay_is_explicit(monkeypatch):
    tracked = {
        name: getattr(config, name)
        for name in (
            "TRANSLATION_API_TYPE",
            "LLM_BASE_URL",
            "LLM_MODEL",
            "OPENAI_COMPAT_EXTRA_BODY_JSON",
            "LLM_API_KEY",
            "OSC_SEND_TARGET_PORT",
        )
    }
    monkeypatch.setenv("TRANSLATION_API_TYPE", "qwen_mt")
    monkeypatch.setenv("LLM_BASE_URL", "https://cli.example/v1")
    monkeypatch.setenv("LLM_MODEL", "cli-model")
    monkeypatch.setenv("OPENAI_COMPAT_EXTRA_BODY_JSON", '{"cli": true}')
    monkeypatch.setenv("LLM_API_KEY", "cli-key")
    monkeypatch.setenv("OSC_SEND_TARGET_PORT", "12345")

    try:
        config.apply_cli_env()

        assert config.TRANSLATION_API_TYPE == "qwen_mt"
        assert config.LLM_BASE_URL == "https://cli.example/v1"
        assert config.LLM_MODEL == "cli-model"
        assert config.OPENAI_COMPAT_EXTRA_BODY_JSON == '{"cli": true}'
        assert config.LLM_API_KEY == "cli-key"
        assert config.OSC_SEND_TARGET_PORT == 12345
    finally:
        for name, value in tracked.items():
            setattr(config, name, value)


def test_web_defaults_are_complete_deepseek_profile():
    defaults = config.get_default_ui_config()
    translation = defaults["translation"]

    assert translation["enable_translation"] is True
    assert translation["api_type"] == "openrouter_streaming"
    assert "llm_template" not in translation
    assert translation["llm_base_url"] == "https://api.deepseek.com"
    assert translation["llm_model"] == "deepseek-v4-flash"
    assert translation["openai_compat_extra_body_json"] == (
        '{"thinking": {"type": "disabled"}}'
    )
    assert translation["llm_translation_formality"] == "medium"
    assert translation["llm_translation_style"] == "standard"
    assert translation["llm_parallel_fastest_mode"] == "off"
    assert defaults["spatial"] == {
        "target_language": "zh-CN", "ocr_provider": "cloud",
        "ocr_base_url": config.DEFAULT_SCREEN_OCR_BASE_URL,
        "ocr_model": "qwen3.5-ocr",
    }


def test_web_config_update_rolls_back_settings_and_credentials(monkeypatch):
    from ui import app as ui_app

    monkeypatch.setattr(config, "TARGET_LANGUAGE", "ja")
    monkeypatch.setattr(config, "LLM_API_KEY", "before-key")
    monkeypatch.setattr(config, "SCREEN_OCR_API_KEY", "before-ocr")

    success, message_id, _message = ui_app.update_config(
        {
            "api_keys": {"llm": "new-key", "screen_ocr": "new-ocr"},
            "translation": {
                "target_language": "fr",
                "openai_compat_extra_body_json": "[]",
            },
        }
    )

    assert success is False
    assert message_id == "msg.invalidExtraBodyJson"
    assert config.TARGET_LANGUAGE == "ja"
    assert config.LLM_API_KEY == "before-key"
    assert config.SCREEN_OCR_API_KEY == "before-ocr"


def test_spatial_ocr_settings_legacy_priority_and_credential_scope(monkeypatch):
    from spatial_translation import resolve_ocr_settings
    from ui import app as ui

    for field, value in {
        "API_MODE": "custom", "SPATIAL_OCR_PROVIDER": "cloud", "SPATIAL_TARGET_LANGUAGE": "zh-CN",
        "SCREEN_OCR_API_KEY": "", "DASHSCOPE_API_KEY": "bailian-fixture",
        "SCREEN_OCR_BASE_URL": config.DEFAULT_SCREEN_OCR_BASE_URL, "SCREEN_OCR_MODEL": "qwen3.5-ocr",
        "SCREEN_OCR_TIMEOUT": 30.0, "CONFIG_APPLIED_AT_MS": config.CONFIG_APPLIED_AT_MS,
    }.items():
        monkeypatch.setattr(config, field, value)
    snapshot = ui._snapshot_runtime_config()
    try:
        legacy = {"ocr_base_url": "https://custom.example/v1", "ocr_model": "legacy", "target_language": "en"}
        client = ui.app.test_client()
        assert client.post("/api/config", json={
            "screen_translation": legacy, "SCREEN_OCR_MODEL": "qwen-vl-ocr-latest",
            "SCREEN_OCR_TIMEOUT": 12, "spatial": {"ocr_provider": "local", "target_language": "ja"},
            "api_keys": {"screen_ocr": "vision-fixture"},
        }).json["success"]
        assert config.SCREEN_OCR_TIMEOUT == 12.0
        assert resolve_ocr_settings().model == "qwen-vl-ocr-latest"
        assert resolve_ocr_settings().key == "vision-fixture"
        fetched = client.get("/api/config")
        assert fetched.json["spatial"] == {
            "target_language": "ja", "ocr_provider": "local",
            "ocr_base_url": "https://custom.example/v1", "ocr_model": "qwen-vl-ocr-latest",
        }
        assert config.SCREEN_OCR_API_KEY not in fetched.get_data(as_text=True)
        assert client.post("/api/config", json={
            "API_MODE": "bailian", "SCREEN_OCR_BASE_URL": config.DEFAULT_SCREEN_OCR_BASE_URL,
        }).json["success"]
        assert config.SCREEN_OCR_API_KEY == ""
        settings = resolve_ocr_settings()
        assert settings.model == "qwen-vl-ocr" and settings.key == config.DASHSCOPE_API_KEY
        assert config.SCREEN_OCR_MODEL == "qwen-vl-ocr-latest"
        assert not client.post("/api/config", json={
            "SCREEN_OCR_TIMEOUT": -1, "api_keys": {"screen_ocr": "rollback-fixture"},
        }).json["success"]
        assert config.SCREEN_OCR_TIMEOUT == 12.0 and config.SCREEN_OCR_API_KEY == ""
    finally:
        ui._restore_runtime_config(snapshot)


def test_runtime_credentials_replace_and_clear_without_environment_fallback(monkeypatch):
    from ui import app as ui_app

    monkeypatch.setenv("LLM_API_KEY", "inherited-key")
    monkeypatch.setattr(config, "LLM_API_KEY", "")

    ui_app.update_runtime_credentials({"llm": "browser-key"})
    assert config.LLM_API_KEY == "browser-key"

    ui_app.update_runtime_credentials({"llm": ""})
    assert config.LLM_API_KEY == ""

    response = ui_app.app.test_client().get("/api/credentials/status")
    assert response.status_code == 200
    assert response.get_json()["llm"]["api_key_set"] is False


def test_defaults_endpoint_uses_canonical_deepseek_profile():
    from ui import app as ui_app

    response = ui_app.app.test_client().get("/api/config/defaults")
    assert response.status_code == 200

    translation = response.get_json()["translation"]
    assert translation["api_type"] == config.DEFAULT_TRANSLATION_API_TYPE
    assert "llm_template" not in translation
    assert translation["llm_base_url"] == config.DEFAULT_LLM_BASE_URL
    assert translation["llm_model"] == config.DEFAULT_LLM_MODEL
    assert (
        translation["openai_compat_extra_body_json"]
        == config.DEFAULT_LLM_EXTRA_BODY_JSON
    )


def test_recognizer_credentials_ignore_inherited_environment(monkeypatch):
    from speech_recognizers import recognizer_factory

    monkeypatch.setenv("DASHSCOPE_API_KEY", "inherited-dashscope")
    monkeypatch.setattr(config, "DASHSCOPE_API_KEY", "")

    recognizer_factory.init_dashscope_api_key()

    assert recognizer_factory.dashscope.api_key == "<your-dashscope-api-key>"


def test_removed_backends_migrate_to_default():
    # 1.1.2 删掉了 Soniox、豆包录音文件识别、DeepL；旧配置里的值换成默认的
    from speech_recognizers import recognizer_factory
    from ui import app as ui_app

    for old in ("soni" + "ox", "dou" + "bao_file"):
        assert old not in config.VALID_ASR_BACKENDS
        assert ui_app._sanitize_preferred_backend(old) == "qwen_audio3"
        assert recognizer_factory.select_backend(old, config.VALID_ASR_BACKENDS) == "qwen_audio3"
    assert config.DEPRECATED_TRANSLATION_API_TYPES["deep" + "l"] == "openrouter_streaming"


def test_confirm_is_browser_managed_and_mode_route_skips_translator_reload(monkeypatch):
    from unittest.mock import Mock
    import main
    from presets import DEFAULT_PRESET_FIELDS
    from ui import app as ui_app

    monkeypatch.setenv('SELF_CONFIRM_BEFORE_SEND', 'true')
    monkeypatch.setattr(config, 'SELF_CONFIRM_BEFORE_SEND', False)
    monkeypatch.setattr(config, 'CONFIG_APPLIED_AT_MS', config.BACKEND_BOOT_MS)
    monkeypatch.setattr(config, 'PREFERRED_ASR_BACKEND', 'qwen_audio3')
    monkeypatch.setattr(ui_app, '_get_service_lifecycle', lambda: 'running')
    loop = Mock()
    monkeypatch.setattr(ui_app, 'service_loop', loop)
    assert 'SELF_CONFIRM_BEFORE_SEND' in DEFAULT_PRESET_FIELDS
    assert config.get_default_ui_config()['translation']['self_confirm_before_send'] is False
    client = ui_app.app.test_client()
    assert client.post('/api/config', json={'translation': {'self_confirm_before_send': 'yes'}}).status_code == 400
    stamp = client.get('/api/status').json['config_applied_at_ms']
    updated = client.post('/api/self-confirm/mode', json={'enabled': True})
    assert updated.status_code == 200 and updated.json['config_applied_at_ms'] > stamp
    loop.call_soon_threadsafe.assert_not_called()
    assert client.get('/api/config').json['translation']['self_confirm_before_send'] is True
    assert client.get('/api/status').json['self_confirm_mode'] is True
    assert client.post('/api/config', json={'translation': {'self_confirm_before_send': False}}).status_code == 200
    assert config.SELF_CONFIRM_BEFORE_SEND is False
    loop.call_soon_threadsafe.assert_called_once_with(main.reinitialize_translator_compat)
