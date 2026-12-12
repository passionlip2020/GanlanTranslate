"""Tests for pipeline orchestration functions."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from streaming_translation import (
    DEFAULT_API_TYPE,
    TRANSLATION_API_CLASS_REGISTRY,
    TranslationConfig,
    clear_translation_contexts,
    ensure_secondary_translator,
    is_streaming_translation_mode,
    reinitialize_translator,
    reverse_translation,
    translate_with_backend,
    update_secondary_translator,
)
from streaming_translation.pipeline import (
    _get_api_class,
    _is_primary_config_changed,
    _normalize_optional_language_code,
    close_translation_apis,
)


# ── Helpers ───────────────────────────────────────────────────────────

class MockState:
    def __init__(self):
        self.translation_api = None
        self.translator = None
        self.secondary_translation_api = None
        self.secondary_translator = None
        self.backwards_translation_api = None
        self.backwards_translator = None
        self.translation_api_type = None
        self.target_language = None
        self.secondary_target_language = None


# ── Normalize helpers ─────────────────────────────────────────────────

class TestNormalizeOptionalLanguageCode:
    def test_none(self):
        assert _normalize_optional_language_code(None) is None

    def test_empty_string(self):
        assert _normalize_optional_language_code("") is None

    def test_whitespace(self):
        assert _normalize_optional_language_code("  ") is None

    def test_valid_code(self):
        assert _normalize_optional_language_code("ja") == "ja"
        assert _normalize_optional_language_code(" zh-CN ") == "zh-CN"
        assert _normalize_optional_language_code("en") == "en"


# ── API Registry ──────────────────────────────────────────────────────

class TestAPIRegistry:
    def test_has_all_backends(self):
        expected = {
            "google_web", "google_dictionary", "openrouter",
            "openrouter_streaming", "qwen_mt", "local_llm",
        }
        assert set(TRANSLATION_API_CLASS_REGISTRY.keys()) == expected

    def test_get_api_class_exists(self):
        from streaming_translation.api.qwen_mt import QwenMTAPI
        assert _get_api_class("qwen_mt") is QwenMTAPI

    def test_removed_backends_fall_back_to_default(self):
        # 1.1.2 删掉了 DeepL：旧配置里的 deepl / 混合模式都用默认的 LLM 流式
        from streaming_translation.api.openrouter import OpenRouterStreamingAPI
        assert _get_api_class("deepl") is OpenRouterStreamingAPI
        assert _get_api_class("openrouter_streaming_deepl_hybrid") is OpenRouterStreamingAPI

    def test_get_api_class_fallback_to_default(self):
        from streaming_translation.api.openrouter import OpenRouterStreamingAPI
        assert _get_api_class("nonexistent") is OpenRouterStreamingAPI

    def test_default_api_type(self):
        assert DEFAULT_API_TYPE == "openrouter_streaming"


# ── Streaming mode helpers ────────────────────────────────────────────

class TestStreamingModeHelpers:
    def test_is_streaming_true(self):
        assert is_streaming_translation_mode("openrouter_streaming") is True

    def test_is_streaming_false(self):
        assert is_streaming_translation_mode("openrouter") is False
        assert is_streaming_translation_mode("qwen_mt") is False
        assert is_streaming_translation_mode("google_web") is False


# ── reinitialize_translator ───────────────────────────────────────────

class TestReinitializeTranslator:
    def test_sets_primary_translator(self):
        state = MockState()
        cfg = TranslationConfig(
            target_language="de",
            translation_api_type="qwen_mt",
            dashscope_api_key="test-key",
        )
        with patch("streaming_translation.api.qwen_mt.OpenAI") as mock_openai:
            mock_openai.return_value = MagicMock()
            reinitialize_translator(state, cfg)

        assert state.translator is not None
        assert state.translation_api_type == "qwen_mt"
        assert state.target_language == "de"

    def test_secondary_translator_when_configured(self):
        state = MockState()
        cfg = TranslationConfig(
            target_language="en",
            secondary_target_language="ja",
            translation_api_type="qwen_mt",
            dashscope_api_key="test-key",
        )
        with patch("streaming_translation.api.qwen_mt.OpenAI") as mock_openai:
            mock_openai.return_value = MagicMock()
            reinitialize_translator(state, cfg)

        assert state.secondary_translator is not None
        assert state.secondary_target_language == "ja"

    def test_no_secondary_when_none(self):
        state = MockState()
        cfg = TranslationConfig(
            target_language="en",
            secondary_target_language=None,
            translation_api_type="qwen_mt",
            dashscope_api_key="test-key",
        )
        with patch("streaming_translation.api.qwen_mt.OpenAI") as mock_openai:
            mock_openai.return_value = MagicMock()
            reinitialize_translator(state, cfg)

        assert state.secondary_translator is None

    @pytest.mark.parametrize(("api_type", "reverse_api_type"), [
        ("openrouter_streaming", "openrouter"),
        ("openrouter", "openrouter"),
        ("qwen_mt", "qwen_mt"),
        ("local_llm", "local_llm"),
        ("google_web", "google_web"),
        ("google_dictionary", "google_dictionary"),
    ])
    def test_backwards_translator_follows_backend(self, api_type, reverse_api_type):
        state = MockState()
        cfg = TranslationConfig(
            target_language="ja",
            secondary_target_language="de",
            translation_api_type=api_type,
            dashscope_api_key="test-key",
            llm_api_key="test-key",
            llm_base_url="https://example.test/v1",
            llm_model="test-model",
            llm_timeout=7,
            proxy_url="http://localhost:1234",
            translation_context_aware=True,
            terminology_enabled=True,
        )
        with (
            patch("streaming_translation.api.qwen_mt.OpenAI"),
            patch("streaming_translation.api.openrouter.OpenAI"),
            patch("streaming_translation.api.google_web.GoogleWebTranslatorAPI"),
            patch("streaming_translation.api.local_llm.LocalTranslationEngine"),
        ):
            reinitialize_translator(state, cfg)
            try:
                backwards_api = state.backwards_translation_api
                assert type(backwards_api) is TRANSLATION_API_CLASS_REGISTRY[reverse_api_type]
                assert state.backwards_translator.translation_api is backwards_api
                assert state.backwards_translator.context_aware is False
                assert state.backwards_translator.terminology_manager is None

                if api_type == "local_llm":
                    assert backwards_api is state.translation_api is state.secondary_translation_api
                else:
                    assert backwards_api is not state.translation_api
                    assert backwards_api is not state.secondary_translation_api

                if reverse_api_type == "openrouter":
                    assert backwards_api.streaming_mode is False
                    assert backwards_api.model == cfg.llm_model
                    assert backwards_api.timeout == cfg.llm_timeout
                    assert backwards_api._client_mgr.base_url == cfg.llm_base_url
                    assert backwards_api._client_mgr.proxy_url == cfg.proxy_url
                    assert backwards_api._client_mgr.api_key == cfg.llm_api_key
            finally:
                close_translation_apis(state)

    @pytest.mark.parametrize("api_type", ["openrouter", "openrouter_streaming", "qwen_mt"])
    def test_cloud_backwards_translation_uses_original_language(self, api_type):
        from types import SimpleNamespace

        state = MockState()
        cfg = TranslationConfig(
            target_language="fr",
            translation_api_type=api_type,
            dashscope_api_key="test-key",
            llm_api_key="test-key",
            llm_base_url="https://example.test/v1",
            llm_model="test-model",
            proxy_url="",
            terminology_enabled=True,
        )
        with (
            patch("streaming_translation.api.qwen_mt.OpenAI") as dashscope,
            patch("streaming_translation.api.openrouter.OpenAI") as openai,
        ):
            reinitialize_translator(state, cfg)
            try:
                client = dashscope.return_value if api_type == "qwen_mt" else openai.return_value
                request = client.chat.completions.create
                request.return_value = SimpleNamespace(choices=[
                    SimpleNamespace(message=SimpleNamespace(content=" Hola ")),
                ])
                for _ in range(2):
                    assert reverse_translation(state.backwards_translator, "Bonjour", "fr", "es") == "Hola"
                kwargs = request.call_args.kwargs
                assert request.call_count == 2
                if api_type == "qwen_mt":
                    options = kwargs["extra_body"]["translation_options"]
                    assert (options["source_lang"], options["target_lang"]) == ("fr", "es")
                    assert "tm_list" not in options
                else:
                    assert kwargs.get("stream", False) is False
                    assert "SPANISH (es)" in kwargs["messages"][0]["content"]
                    assert kwargs["messages"][-1]["content"] == "Translate this: Bonjour"
            finally:
                close_translation_apis(state)

    def test_reinitialize_closes_distinct_old_backends(self):
        state = MockState()
        state.translation_api = MagicMock(spec=["close"])
        state.secondary_translation_api = state.translation_api
        state.backwards_translation_api = MagicMock(spec=["close_sync", "close"])
        primary, backwards = state.translation_api, state.backwards_translation_api

        reinitialize_translator(state, TranslationConfig(
            translation_api_type="google_dictionary", proxy_url="",
        ))
        primary.close.assert_called_once_with()
        backwards.close_sync.assert_called_once_with()
        backwards.close.assert_not_called()
        close_translation_apis(state)

    def test_streaming_mode_sets_partial(self):
        state = MockState()
        cfg = TranslationConfig(
            target_language="en",
            translation_api_type="openrouter_streaming",
            llm_base_url="https://test.ai/v1",
            llm_model="test",
            llm_api_key="test-key",
            proxy_url=None,
        )
        with patch("streaming_translation.api.openrouter.OpenAI"):
            reinitialize_translator(state, cfg)
        assert cfg.translate_partial_results is True

    def test_reinitialize_clears_existing_contexts_before_switch(self):
        state = MockState()
        old_primary = MagicMock()
        old_secondary = MagicMock()
        old_backwards = MagicMock()
        state.translator = old_primary
        state.secondary_translator = old_secondary
        state.backwards_translator = old_backwards
        cfg = TranslationConfig(
            target_language="de",
            translation_api_type="qwen_mt",
            dashscope_api_key="test-key",
        )
        with patch("streaming_translation.api.qwen_mt.OpenAI") as mock_openai:
            mock_openai.return_value = MagicMock()
            reinitialize_translator(state, cfg)

        old_primary.clear_contexts.assert_called_once()
        old_secondary.clear_contexts.assert_called_once()
        old_backwards.clear_contexts.assert_called_once()


class TestPrimaryConfigChanged:
    def test_detects_active_llm_config_changes(self):
        state = MockState()
        cfg = TranslationConfig(
            target_language="ja",
            translation_api_type="openrouter",
            llm_base_url="https://api.example.com/v1",
            llm_model="model-a",
            llm_api_key="key-a",
            llm_extra_body_json='{"provider": "a"}',
        )
        with patch("streaming_translation.api.openrouter.OpenAI"):
            reinitialize_translator(state, cfg)

        assert _is_primary_config_changed(state, cfg) is False
        assert _is_primary_config_changed(
            state,
            TranslationConfig(
                target_language="ja",
                translation_api_type="openrouter",
                llm_base_url="https://api.example.com/v2",
                llm_model="model-a",
                llm_api_key="key-a",
                llm_extra_body_json='{"provider": "a"}',
            ),
        ) is True
        assert _is_primary_config_changed(
            state,
            TranslationConfig(
                target_language="ja",
                translation_api_type="openrouter",
                llm_base_url="https://api.example.com/v1",
                llm_model="model-b",
                llm_api_key="key-a",
                llm_extra_body_json='{"provider": "a"}',
            ),
        ) is True
        assert _is_primary_config_changed(
            state,
            TranslationConfig(
                target_language="ja",
                translation_api_type="openrouter",
                llm_base_url="https://api.example.com/v1",
                llm_model="model-a",
                llm_api_key="key-b",
                llm_extra_body_json='{"provider": "a"}',
            ),
        ) is True
        assert _is_primary_config_changed(
            state,
            TranslationConfig(
                target_language="ja",
                translation_api_type="openrouter",
                llm_base_url="https://api.example.com/v1",
                llm_model="model-a",
                llm_api_key="key-a",
                llm_extra_body_json='{"provider": "b"}',
            ),
        ) is True

    def test_ignores_inactive_llm_config_changes(self):
        state = MockState()
        cfg = TranslationConfig(
            target_language="ja",
            translation_api_type="qwen_mt",
            dashscope_api_key="dashscope-key",
            llm_base_url="https://api.example.com/v1",
            llm_model="model-a",
        )
        with patch("streaming_translation.api.qwen_mt.OpenAI") as mock_openai:
            mock_openai.return_value = MagicMock()
            reinitialize_translator(state, cfg)

        changed_inactive_llm = TranslationConfig(
            target_language="ja",
            translation_api_type="qwen_mt",
            dashscope_api_key="dashscope-key",
            llm_base_url="https://api.example.com/v2",
            llm_model="model-b",
        )
        assert _is_primary_config_changed(state, changed_inactive_llm) is False


class TestClearTranslationContexts:
    def test_clears_each_translator_once(self):
        state = MockState()
        shared = MagicMock()
        state.translator = shared
        state.secondary_translator = shared
        state.backwards_translator = MagicMock()

        cleared = clear_translation_contexts(state)

        assert cleared == 2
        shared.clear_contexts.assert_called_once()
        state.backwards_translator.clear_contexts.assert_called_once()


# ── update_secondary_translator ───────────────────────────────────────

class TestUpdateSecondaryTranslator:
    def test_adds_secondary(self):
        state = MockState()
        state.secondary_target_language = None
        state.secondary_translator = None
        cfg = TranslationConfig(
            secondary_target_language="fr",
            translation_api_type="qwen_mt",
            dashscope_api_key="test-key",
        )
        with patch("streaming_translation.api.qwen_mt.OpenAI") as mock_openai:
            mock_openai.return_value = MagicMock()
            update_secondary_translator(state, cfg)
        assert state.secondary_target_language == "fr"
        assert state.secondary_translator is not None

    def test_removes_secondary(self):
        state = MockState()
        state.secondary_target_language = "fr"
        state.secondary_translator = MagicMock()
        cfg = TranslationConfig(secondary_target_language=None)
        update_secondary_translator(state, cfg)
        assert state.secondary_target_language is None
        assert state.secondary_translator is None

    def test_no_change_skips(self):
        state = MockState()
        state.secondary_target_language = "fr"
        state.secondary_translator = MagicMock()
        cfg = TranslationConfig(secondary_target_language="fr")
        update_secondary_translator(state, cfg)
        # Should not recreate
        assert state.secondary_translator is not None


# ── ensure_secondary_translator ───────────────────────────────────────

class TestEnsureSecondaryTranslator:
    def test_returns_false_when_no_target(self):
        state = MockState()
        cfg = TranslationConfig()
        assert ensure_secondary_translator(state, None, cfg) is False

    def test_returns_true_when_already_set(self):
        state = MockState()
        state.secondary_target_language = "ja"
        state.secondary_translator = MagicMock()
        cfg = TranslationConfig()
        assert ensure_secondary_translator(state, "ja", cfg) is True

    def test_creates_and_returns_true(self):
        state = MockState()
        cfg = TranslationConfig(
            translation_api_type="qwen_mt",
            dashscope_api_key="test-key",
        )
        with patch("streaming_translation.api.qwen_mt.OpenAI") as mock_openai:
            mock_openai.return_value = MagicMock()
            result = ensure_secondary_translator(state, "de", cfg)
        assert result is True
        assert state.secondary_translator is not None
        assert state.secondary_target_language == "de"


# ── translate_with_backend ────────────────────────────────────────────

class TestTranslateWithBackend:
    def test_translate_called(self):
        mock_translator = MagicMock()
        mock_translator.translate.return_value = "Hallo"
        result = translate_with_backend(
            mock_translator,
            "Hello", "de",
            source_language="en", context_prefix="Chat:",
        )
        assert result == "Hallo"
        mock_translator.translate.assert_called_once()

    def test_passes_previous_translation(self):
        mock_translator = MagicMock()
        mock_translator.translate.return_value = "Hello World"
        translate_with_backend(
            mock_translator,
            "Hola Mundo", "en",
            previous_translation="Hola",
            source_language="es",
        )
        _, kwargs = mock_translator.translate.call_args
        assert kwargs.get("previous_translation") == "Hola"

    def test_record_history_default_true(self):
        mock_translator = MagicMock()
        mock_translator.translate.return_value = "test"
        translate_with_backend(mock_translator, "test", "en", source_language="en")
        _, kwargs = mock_translator.translate.call_args
        assert kwargs.get("record_history") is True

    def test_record_history_false(self):
        mock_translator = MagicMock()
        mock_translator.translate.return_value = "test"
        translate_with_backend(mock_translator, "test", "en",
                              source_language="en", record_history=False)
        _, kwargs = mock_translator.translate.call_args
        assert kwargs.get("record_history") is False

    def test_detected_source_language_passed(self):
        mock_translator = MagicMock()
        mock_translator.translate.return_value = "test"
        translate_with_backend(mock_translator, "test", "en",
                              source_language="auto",
                              detected_source_language="ja")
        _, kwargs = mock_translator.translate.call_args
        assert kwargs.get("detected_source_language") == "ja"


# ── reverse_translation ───────────────────────────────────────────────

class TestReverseTranslation:
    def test_success(self):
        mock_bt = MagicMock()
        mock_bt.translate.return_value = "Hello"
        result = reverse_translation(mock_bt, "Hola", "es", "en")
        assert result == "Hello"

    def test_exception_returns_none(self):
        mock_bt = MagicMock()
        mock_bt.translate.side_effect = RuntimeError("fail")
        result = reverse_translation(mock_bt, "Hola", "es", "en")
        assert result is None
