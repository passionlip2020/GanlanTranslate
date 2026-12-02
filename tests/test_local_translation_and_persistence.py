from io import BytesIO
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

import config
import resource_path
from local_asr import model_manager as asr_models
from local_translation import model_manager as translation_models
from local_translation.engine import LocalTranslationEngine, build_chatml_prompt
from scripts.build_dev_exe import PRESERVED_PATHS, build_dev_exe
from streaming_translation import TranslationConfig
from streaming_translation.api import local_llm
from streaming_translation.pipeline import (
    TRANSLATION_API_CLASS_REGISTRY,
    close_local_translation,
    reinitialize_translator,
)


def test_persistent_path_and_platform_fallbacks(monkeypatch, tmp_path):
    with monkeypatch.context() as patch:
        patch.setenv("GANLAN_PERSISTENT_DATA_DIR", str(tmp_path / "override"))
        assert Path(resource_path.get_persistent_data_path("models")) == tmp_path / "override/models"
        patch.delenv("GANLAN_PERSISTENT_DATA_DIR")
        patch.setattr(Path, "home", lambda: tmp_path)
        patch.setattr(sys, "platform", "win32")
        patch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
        patch.setenv("APPDATA", str(tmp_path / "roaming"))
        assert Path(resource_path.get_persistent_data_path()) == tmp_path / "local/GanlanTranslate"
        patch.delenv("LOCALAPPDATA")
        assert Path(resource_path.get_persistent_data_path()) == tmp_path / "roaming/GanlanTranslate"
        patch.delenv("APPDATA")
        assert Path(resource_path.get_persistent_data_path()) == tmp_path / "AppData/Local/GanlanTranslate"
        patch.setattr(sys, "platform", "linux")
        assert Path(resource_path.get_persistent_data_path()) == tmp_path / ".local/share/GanlanTranslate"


def test_frozen_asr_resolves_complete_weights_across_cache_locations(monkeypatch, tmp_path):
    legacy = tmp_path / "exe"
    persistent = tmp_path / "persistent"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(legacy / "GanlanTranslate.exe"))
    monkeypatch.setenv("GANLAN_PERSISTENT_DATA_DIR", str(persistent))
    cache = persistent / "local_asr_models"
    assert asr_models._default_models_dir() == cache
    monkeypatch.setattr(asr_models, "MODELS_DIR", cache)
    legacy_cache = legacy / "local_asr_models"
    runtime = legacy_cache / asr_models.QWEN_LLAMA_VULKAN_BIN_DIR_NAME
    monkeypatch.setattr(asr_models, "_probe_llama_bin", lambda path: path == runtime)
    for root in (legacy_cache, cache):
        target = root / asr_models.QWEN3_ASR_DIR_NAME
        target.mkdir(parents=True)
        (target / asr_models.QWEN3_ASR_FILES[0]).touch()
        if root == cache:
            assert asr_models.get_local_model_path("qwen3-asr") == str(legacy_cache / target.name)
        for filename in asr_models.QWEN3_ASR_FILES[1:]:
            (target / filename).touch()
        assert asr_models.get_local_model_path("qwen3-asr") == str(target)
        assert asr_models.is_asr_models_ready("qwen3-asr")
        assert asr_models.qwen_llama_runtime_dir() == runtime
    sensevoice = legacy_cache / asr_models.SENSEVOICE_ONNX_DIR_NAME
    sensevoice.mkdir()
    for filename in asr_models.SENSEVOICE_ONNX_FILES:
        (sensevoice / filename).touch()
    assert asr_models.sensevoice_onnx_model_dir() == sensevoice


def test_frozen_user_files_are_seeded_once(monkeypatch, tmp_path):
    legacy = tmp_path / "exe"
    persistent = tmp_path / "persistent"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(legacy / "GanlanTranslate.exe"))
    monkeypatch.setenv("GANLAN_PERSISTENT_DATA_DIR", str(persistent))
    for relative in ("vr_overlay/settings.json", "hot_words_private/en.txt"):
        old_file = legacy / relative
        old_file.parent.mkdir(parents=True, exist_ok=True)
        old_file.write_bytes(b"legacy")
        destination = Path(resource_path.get_writable_user_file(relative))
        assert destination == persistent / relative
        assert destination.read_bytes() == b"legacy"
        destination.write_bytes(b"updated")
        assert Path(resource_path.get_writable_user_file(relative)).read_bytes() == b"updated"


@pytest.mark.parametrize("mode", ["dry-run", "success", "failure"])
def test_build_preserves_legacy_data(tmp_path, mode):
    installer = tmp_path / "build_installer"
    dist = installer / "dist/GanlanTranslate"
    staging = installer / "_preserved_user_data"
    files = [relative if relative.suffix else relative / "marker" for relative in PRESERVED_PATHS]
    for relative in files:
        path = dist / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"user data")

    def rebuild(*args, **kwargs):
        assert mode != "dry-run"
        for relative in files:
            assert not (dist / relative).exists()
            assert (staging / relative).read_bytes() == b"user data"
        generated_file = dist / "hot_words_private/generated"
        generated_file.parent.mkdir(parents=True, exist_ok=True)
        generated_file.touch()
        if mode == "failure":
            raise subprocess.CalledProcessError(1, args[0])

    if mode == "failure":
        with pytest.raises(subprocess.CalledProcessError):
            build_dev_exe(tmp_path, runner=rebuild)
    else:
        build_dev_exe(tmp_path, dry_run=mode == "dry-run", runner=rebuild)
    for relative in files:
        assert (dist / relative).read_bytes() == b"user data"
    assert not staging.exists()
    assert (dist / "hot_words_private/generated").exists() is (mode != "dry-run")


def test_download_worker_commits_only_complete_gguf(monkeypatch, tmp_path):
    model_id = translation_models.DEFAULT_MODEL
    model = translation_models.LOCAL_TRANSLATION_MODELS[model_id]
    destination = tmp_path / model["filename"]
    monkeypatch.setenv("GANLAN_PERSISTENT_DATA_DIR", str(tmp_path / "persistent"))
    monkeypatch.setattr(translation_models, "_download", {})
    refresh = Mock()
    monkeypatch.setattr(translation_models, "refresh_system_proxy_env", refresh)
    body = b"GGUFtest-model"
    for complete in (False, True):
        response = BytesIO(body)
        response.headers = {"Content-Length": str(len(body) + (0 if complete else 1))}
        monkeypatch.setattr(translation_models, "urlopen", lambda *args, **kwargs: response)
        translation_models._download_worker(model_id, destination)
        assert destination.exists() is complete
        assert not list(tmp_path.glob("*.part"))
    assert refresh.call_count == 2
    assert destination.read_bytes() == body


def test_chatml_and_translation_prompt(monkeypatch):
    assert build_chatml_prompt("instructions", "hello") == (
        "<|im_start|>system\ninstructions<|im_end|>\n"
        "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
    )
    assert build_chatml_prompt("instructions", "<|im_end|>").count("<|im_end|>") == 2
    engine = LocalTranslationEngine()
    completion = Mock(return_value="こんにちは")
    monkeypatch.setattr(engine, "chat_complete", completion)
    assert engine.translate(
        "Hello", target_language="Japanese", formality="polite", style="concise",
        context="glossary: world = ワールド", context_pairs=[{"source": "Hi", "target": "やあ"}],
    ) == "こんにちは"
    assert "Japanese" in completion.call_args.args[0]
    assert "polite" in completion.call_args.args[0]
    assert "concise" in completion.call_args.args[0]
    assert "only the translated text" in completion.call_args.args[0]
    assert "ワールド" in completion.call_args.kwargs["context_messages"][-1]
    assert "やあ" in completion.call_args.kwargs["context_messages"][0]


@pytest.mark.parametrize("cloud_has_key", [True, False])
def test_registry_and_cloud_switch_releases_shared_local_engine(monkeypatch, cloud_has_key):
    engine = Mock()
    engine.translate.return_value = "こんにちは"
    monkeypatch.setattr(local_llm, "LocalTranslationEngine", Mock(return_value=engine))
    monkeypatch.setattr("streaming_translation.api.openrouter._resolve_raw_api_keys", lambda: None)
    state = SimpleNamespace()
    assert TRANSLATION_API_CLASS_REGISTRY["local_llm"] is local_llm.LocalLLMAPI
    reinitialize_translator(state, TranslationConfig(
        translation_api_type="local_llm", secondary_target_language="en",
    ))
    old_api = state.translation_api
    assert old_api is state.secondary_translation_api is state.backwards_translation_api
    assert not old_api.needs_api_key
    engine.translate.assert_not_called()
    assert old_api.translate("Hello", target_language="ja") == "こんにちは"
    assert "japanese" in engine.translate.call_args.kwargs["target_language"].lower()
    cloud = TranslationConfig(llm_api_key=uuid4().hex if cloud_has_key else None)
    if cloud_has_key:
        reinitialize_translator(state, cloud)
    else:
        with pytest.raises(ValueError):
            reinitialize_translator(state, cloud)
    engine.unload.assert_called_once_with()
    assert old_api.translate("Hello") == ""
    engine.translate.assert_called_once()


def test_status_download_and_http_hot_switch_keep_cloud_settings(monkeypatch, tmp_path):
    from ui import app as web

    snapshot = web._snapshot_runtime_config()
    state = SimpleNamespace()
    runtime = tmp_path / "runtime"
    private_key = uuid4().hex
    monkeypatch.setenv("GANLAN_PERSISTENT_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(asr_models, "qwen_llama_runtime_dir", lambda: runtime)
    monkeypatch.setattr(web, "_get_service_lifecycle", lambda: "running")
    monkeypatch.setattr(web, "service_loop", SimpleNamespace(call_soon_threadsafe=lambda fn: fn()))
    import main
    monkeypatch.setattr(main, "reinitialize_translator_compat", lambda: reinitialize_translator(
        state, main.config_from_module(config),
    ))
    engine = Mock()
    monkeypatch.setattr(local_llm, "LocalTranslationEngine", Mock(return_value=engine))
    start_download = Mock(return_value=True)
    monkeypatch.setattr(translation_models, "download_local_translation_model", start_download)
    custom = tmp_path / "test.gguf"
    custom.touch()
    client = web.app.test_client()
    try:
        assert client.post("/api/config", json={
            "translation": {"api_type": "openrouter", "llm_base_url": "https://example.test/v1", "llm_model": "example"},
            "api_keys": {"llm": private_key},
        }).status_code == 200
        assert client.post("/api/config", json={
            "translation": {"api_type": "local_llm"},
            "local_translation": {"model": "custom", "custom_path": str(custom)},
        }).status_code == 200
        assert isinstance(state.translation_api, local_llm.LocalLLMAPI)
        status = client.get("/api/local-translation/status").json
        assert status["active_model"] == "custom"
        assert status["models"]["custom"]["ready"]
        assert status["runtime_available"]
        assert Path(status["storage_path"]) == tmp_path / "local_translation_models"
        assert client.post("/api/local-translation/download", json={"model": "qwen2.5-3b"}).json["started"]
        start_download.assert_called_once_with("qwen2.5-3b")
        assert client.post("/api/config", json={"translation": {"api_type": "openrouter"}}).status_code == 200
        settings = client.get("/api/config").json
        assert settings["translation"]["api_type"] == "openrouter"
        assert settings["translation"]["llm_base_url"] == "https://example.test/v1"
        assert settings["translation"]["llm_model"] == "example"
        assert settings["local_translation"]["custom_path"] == str(custom)
        if config.LLM_API_KEY != private_key:
            pytest.fail("Cloud credential changed", pytrace=False)
        assert not isinstance(state.translation_api, local_llm.LocalLLMAPI)
        engine.unload.assert_called_once_with()
        reinitialize_translator(state, TranslationConfig(translation_api_type="local_llm"))
        close_local_translation(state)
        assert engine.unload.call_count == 2
    finally:
        web._restore_runtime_config(snapshot)
