"""
Translation pipeline – backend registry, factory, and high-level helpers.

Everything in this module accepts a ``TranslationConfig`` (or individual
parameters) instead of importing a global ``config`` module, making it
suitable for reuse outside of the original host application.
"""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from typing import Optional

from ._config import TranslationConfig
from .api.base import BaseTranslationAPI
from .api.google_dictionary import GoogleDictionaryAPI
from .api.google_web import GoogleWebAPI
from .api.local_llm import LocalLLMAPI
from .api.openrouter import OpenRouterAPI, OpenRouterStreamingAPI
from .api.qwen_mt import QwenMTAPI
from .core.context_aware import ContextAwareTranslator
from terminology_manager import get_terminology_manager

logger = logging.getLogger(__name__)

# ── API class registry ────────────────────────────────────────────────

TRANSLATION_API_CLASS_REGISTRY: dict[str, type[BaseTranslationAPI]] = {
    "google_web": GoogleWebAPI,
    "google_dictionary": GoogleDictionaryAPI,
    "openrouter": OpenRouterAPI,
    "openrouter_streaming": OpenRouterStreamingAPI,
    "qwen_mt": QwenMTAPI,
    "local_llm": LocalLLMAPI,
}

DEFAULT_API_TYPE = "openrouter_streaming"

TRANSLATOR_CONTEXT_ATTRS = (
    "translator",
    "secondary_translator",
    "backwards_translator",
)
TRANSLATION_API_ATTRS = (
    "translation_api",
    "secondary_translation_api",
    "backwards_translation_api",
)


# ── Helpers ───────────────────────────────────────────────────────────

def _normalize_optional_language_code(language: Optional[str]) -> Optional[str]:
    if language is None:
        return None
    normalized = str(language).strip()
    return normalized or None


def is_streaming_translation_mode(api_type: str) -> bool:
    return api_type == "openrouter_streaming"


def _get_api_class(api_type: str) -> type[BaseTranslationAPI]:
    return TRANSLATION_API_CLASS_REGISTRY.get(
        api_type,
        TRANSLATION_API_CLASS_REGISTRY[DEFAULT_API_TYPE],
    )


def _secret_fingerprint(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    normalized = str(value)
    if not normalized:
        return ""
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _primary_config_signature(cfg: TranslationConfig) -> tuple:
    api_type = cfg.translation_api_type
    signature = [
        ("api_type", api_type),
        ("target_language", cfg.target_language),
        ("context_size", cfg.translation_context_size),
        ("context_aware", cfg.translation_context_aware),
        ("proxy_url", cfg.proxy_url),
    ]

    if api_type in ("openrouter", "openrouter_streaming"):
        signature.extend(
            [
                ("llm_base_url", cfg.llm_base_url),
                ("llm_model", cfg.llm_model),
                ("llm_api_key", _secret_fingerprint(cfg.llm_api_key)),
                ("openai_api_key", _secret_fingerprint(cfg.openai_api_key)),
                ("llm_temperature", cfg.llm_temperature),
                ("llm_timeout", cfg.llm_timeout),
                ("llm_max_retries", cfg.llm_max_retries),
                ("llm_formality", cfg.llm_formality),
                ("llm_style", cfg.llm_style),
                ("llm_extra_body_json", cfg.llm_extra_body_json),
                ("llm_parallel_fastest_mode", cfg.llm_parallel_fastest_mode),
            ]
        )

    if api_type == "qwen_mt":
        signature.extend(
            [
                ("dashscope_api_key", _secret_fingerprint(cfg.dashscope_api_key)),
                ("use_international_endpoint", cfg.use_international_endpoint),
            ]
        )

    if api_type == "local_llm":
        signature.extend([
            ("local_translation_model", cfg.local_translation_model),
            ("local_translation_custom_path", cfg.local_translation_custom_path),
            ("local_translation_n_gpu_layers", cfg.local_translation_n_gpu_layers),
            ("local_translation_n_ctx", cfg.local_translation_n_ctx),
            ("llm_formality", cfg.llm_formality),
            ("llm_style", cfg.llm_style),
            ("terminology_enabled", cfg.terminology_enabled),
        ])

    return tuple(signature)


def clear_translation_contexts(
    state,
    attributes: Optional[tuple[str, ...]] = None,
) -> int:
    """Clear accumulated context buffers from translator instances on *state*."""
    cleared = 0
    seen: set[int] = set()
    for attr in attributes or TRANSLATOR_CONTEXT_ATTRS:
        translator = getattr(state, attr, None)
        if translator is None:
            continue
        translator_id = id(translator)
        if translator_id in seen:
            continue
        seen.add(translator_id)
        clear = getattr(translator, "clear_contexts", None)
        if callable(clear):
            clear()
            cleared += 1
    return cleared


# ── Factory ───────────────────────────────────────────────────────────

def _build_api(api_class: type[BaseTranslationAPI], cfg: TranslationConfig) -> BaseTranslationAPI:
    """Instantiate a translation API backend from its class and config."""
    kwargs: dict = {}

    # Common: proxy
    if cfg.proxy_url is not None:
        kwargs["proxy_url"] = cfg.proxy_url

    if issubclass(api_class, (OpenRouterAPI, OpenRouterStreamingAPI)):
        if not cfg.llm_model or not cfg.llm_model.strip():
            raise ValueError("LLM translation model not configured.")
        kwargs["base_url"] = cfg.llm_base_url
        kwargs["model"] = cfg.llm_model
        kwargs["api_key"] = cfg.llm_api_key or cfg.openai_api_key
        kwargs["temperature"] = cfg.llm_temperature
        kwargs["timeout"] = cfg.llm_timeout
        kwargs["max_retries"] = cfg.llm_max_retries
        kwargs["formality"] = cfg.llm_formality
        kwargs["style"] = cfg.llm_style
        kwargs["extra_body_json"] = cfg.llm_extra_body_json
        kwargs["parallel_fastest_mode"] = cfg.llm_parallel_fastest_mode
        kwargs["app_url"] = cfg.llm_app_url
        kwargs["app_title"] = cfg.llm_app_title

    elif issubclass(api_class, QwenMTAPI):
        kwargs["api_key"] = cfg.dashscope_api_key
        kwargs["use_international"] = cfg.use_international_endpoint

    elif issubclass(api_class, LocalLLMAPI):
        kwargs.update(
            model=cfg.local_translation_model, custom_path=cfg.local_translation_custom_path,
            n_gpu_layers=cfg.local_translation_n_gpu_layers, n_ctx=cfg.local_translation_n_ctx,
            formality=cfg.llm_formality, style=cfg.llm_style,
        )

    elif issubclass(api_class, GoogleDictionaryAPI):
        kwargs["proxy_url"] = cfg.proxy_url

    elif issubclass(api_class, GoogleWebAPI):
        kwargs["proxy_url"] = cfg.proxy_url

    return api_class(**kwargs)


def _cloud_chat_configured(cfg: TranslationConfig):
    return bool((cfg.llm_api_key or cfg.openai_api_key) and cfg.llm_base_url and cfg.llm_model)


def dictation_chat_request(cfg: TranslationConfig):
    if not _cloud_chat_configured(cfg):
        return None

    def request(messages, *, timeout, max_tokens):
        api = _build_api(OpenRouterAPI, cfg)
        with api.client:
            return api.request_chat_once(messages, timeout=timeout, max_tokens=max_tokens)

    return request


def correction_json_request(cfg: TranslationConfig):
    """Provide an on-demand correction request when speech-only mode has no translator."""
    if (
        cfg.translation_api_type not in ("openrouter", "openrouter_streaming")
        or not _cloud_chat_configured(cfg)
    ):
        return None

    def request(original, instruction):
        api = _build_api(OpenRouterAPI, cfg)
        with api.client:
            return api.request_correction_json(original, instruction)

    return request


def _build_context_translator(
    api_class: type[BaseTranslationAPI],
    target_language: str,
    cfg: TranslationConfig,
    terminology_manager=None,
    shared_api=None,
) -> tuple[BaseTranslationAPI, ContextAwareTranslator]:
    api_instance = shared_api if shared_api is not None else _build_api(api_class, cfg)
    translator = ContextAwareTranslator(
        translation_api=api_instance,
        max_context_size=cfg.translation_context_size,
        target_language=target_language,
        context_aware=cfg.translation_context_aware,
        terminology_manager=terminology_manager if cfg.terminology_enabled else None,
    )
    return api_instance, translator


def build_spatial_translator(cfg: TranslationConfig) -> ContextAwareTranslator:
    """Build a translation-only client with its own context and transport."""
    api_class = _get_api_class(cfg.translation_api_type)
    if api_class is OpenRouterStreamingAPI:
        api_class = OpenRouterAPI
    _, translator = _build_context_translator(
        api_class, cfg.target_language, cfg,
        get_terminology_manager() if cfg.terminology_enabled else None,
    )
    return translator


# ── State helpers (for host-app state objects) ────────────────────────

def _is_primary_config_changed(state, cfg: TranslationConfig) -> bool:
    signature = _primary_config_signature(cfg)
    current_signature = getattr(state, "_primary_translation_config_signature", None)
    if current_signature is not None:
        return signature != current_signature

    return (
        cfg.translation_api_type != getattr(state, "translation_api_type", None)
        or cfg.target_language != getattr(state, "target_language", None)
        or cfg.translation_context_size != getattr(state, "_last_translation_context_size", None)
        or cfg.translation_context_aware != getattr(state, "_last_translation_context_aware", None)
        or cfg.llm_base_url != getattr(state, "_last_llm_base_url", None)
        or cfg.llm_model != getattr(state, "_last_llm_model", None)
        or _secret_fingerprint(cfg.llm_api_key) != getattr(state, "_last_llm_api_key_fingerprint", None)
        or _secret_fingerprint(cfg.openai_api_key) != getattr(state, "_last_openai_api_key_fingerprint", None)
        or cfg.llm_temperature != getattr(state, "_last_llm_temperature", None)
        or cfg.llm_timeout != getattr(state, "_last_llm_timeout", None)
        or cfg.llm_max_retries != getattr(state, "_last_llm_max_retries", None)
        or cfg.llm_formality != getattr(state, "_last_llm_formality", None)
        or cfg.llm_style != getattr(state, "_last_llm_style", None)
        or cfg.llm_extra_body_json != getattr(state, "_last_llm_extra_body_json", None)
        or _secret_fingerprint(cfg.dashscope_api_key) != getattr(state, "_last_dashscope_api_key_fingerprint", None)
        or cfg.use_international_endpoint != getattr(state, "_last_use_international_endpoint", None)
        or cfg.llm_parallel_fastest_mode != getattr(
            state, "_last_parallel_fastest_mode", None
        )
    )


def ensure_secondary_translator(
    state,
    target_language: Optional[str],
    cfg: Optional[TranslationConfig] = None,
) -> bool:
    """Ensure a secondary translator exists for *target_language*.

    Returns ``True`` if a translator is ready, ``False`` otherwise.
    ``state`` is any object with ``secondary_translator``,
    ``secondary_target_language``, etc. attributes.
    """
    if not target_language:
        _replace_secondary_translator(state, None, None, None)
        return False

    if (
        state.secondary_translator is not None
        and state.secondary_target_language == target_language
    ):
        return True

    if cfg is None:
        cfg = getattr(state, "_translation_config", None)
    if cfg is None:
        cfg = TranslationConfig()

    api_class = _get_api_class(cfg.translation_api_type)
    tm = get_terminology_manager()
    api, translator = _build_context_translator(
        api_class, target_language, cfg, tm, shared_api=_shared_local_api(state),
    )
    _replace_secondary_translator(state, api, translator, target_language)
    logger.info("Secondary translator created: %s", target_language)
    return True


def _shared_local_api(state):
    api = getattr(state, "translation_api", None)
    return api if isinstance(api, LocalLLMAPI) else None


def close_local_translation(state) -> None:
    api = _shared_local_api(state)
    if api is not None:
        api.close()


def _close_translation_apis(*apis) -> None:
    for api in {id(api): api for api in apis if api is not None}.values():
        close = getattr(api, "close_sync", None)
        if not callable(close):
            close = getattr(api, "close", None)
        if not callable(close) or inspect.iscoroutinefunction(close):
            continue
        try:
            # Google Web's synchronous close drives the loop used for its HTTP client.
            if isinstance(api, GoogleWebAPI):
                try:
                    asyncio.get_running_loop()
                except RuntimeError:
                    close()
                else:
                    with ThreadPoolExecutor(max_workers=1) as executor:
                        executor.submit(close).result()
            else:
                close()
        except Exception as exc:
            logger.warning("Failed to close %s (%s)", type(api).__name__, type(exc).__name__)


def close_translation_apis(state) -> None:
    """Close the current backend instances, including any shared API, once."""
    _close_translation_apis(*(getattr(state, attr, None) for attr in TRANSLATION_API_ATTRS))


def _replace_secondary_translator(state, api, translator, target_language) -> None:
    previous = getattr(state, "secondary_translation_api", None)
    state.secondary_translation_api = api
    state.secondary_translator = translator
    state.secondary_target_language = target_language
    if (
        previous is not api
        and previous is not getattr(state, "translation_api", None)
        and previous is not getattr(state, "backwards_translation_api", None)
    ):
        _close_translation_apis(previous)


def reinitialize_translator(state, cfg: TranslationConfig) -> None:
    """(Re)initialise all translator instances on *state* from *cfg*."""
    callback = getattr(state, "recognition_callback", None)
    if callback is not None:
        callback.invalidate_correction()
    if is_streaming_translation_mode(cfg.translation_api_type):
        cfg.translate_partial_results = True

    clear_translation_contexts(state)
    api_class = _get_api_class(cfg.translation_api_type)
    tm = get_terminology_manager()

    if cfg.translation_api_type != "local_llm" and _shared_local_api(state) is not None:
        # Retire the offline backend even if cloud credentials are missing.
        close_translation_apis(state)
        for attr in TRANSLATOR_CONTEXT_ATTRS:
            setattr(state, attr, None)
        state.translation_api = state.secondary_translation_api = state.backwards_translation_api = None
        state._primary_translation_config_signature = None

    secondary_target = _normalize_optional_language_code(cfg.secondary_target_language)
    with ExitStack() as cleanup:
        primary_api, primary = _build_context_translator(
            api_class, cfg.target_language, cfg, tm,
        )
        cleanup.callback(_close_translation_apis, primary_api)

        shared_api = primary_api if isinstance(primary_api, LocalLLMAPI) else None
        secondary_api = secondary = None
        if secondary_target:
            secondary_api, secondary = _build_context_translator(
                api_class, secondary_target, cfg, tm, shared_api=shared_api,
            )
            if secondary_api is not shared_api:
                cleanup.callback(_close_translation_apis, secondary_api)

        backwards_api = shared_api
        if backwards_api is None:
            backwards_class = OpenRouterAPI if api_class is OpenRouterStreamingAPI else api_class
            backwards_api = _build_api(backwards_class, cfg)
            cleanup.callback(_close_translation_apis, backwards_api)
        backwards = ContextAwareTranslator(
            translation_api=backwards_api,
            max_context_size=6,
            target_language="en",
            context_aware=False,
        )
        cleanup.pop_all()

    old_apis = tuple(getattr(state, attr, None) for attr in TRANSLATION_API_ATTRS)
    state.translation_api, state.translator = primary_api, primary
    state.secondary_translation_api, state.secondary_translator = secondary_api, secondary
    state.backwards_translation_api, state.backwards_translator = backwards_api, backwards
    state.translation_api_type = cfg.translation_api_type
    state.target_language = cfg.target_language
    state.secondary_target_language = secondary_target
    state._translation_config = cfg
    state._primary_translation_config_signature = _primary_config_signature(cfg)
    state._last_translation_context_size = cfg.translation_context_size
    state._last_translation_context_aware = cfg.translation_context_aware
    state._last_llm_base_url = cfg.llm_base_url
    state._last_llm_model = cfg.llm_model
    state._last_llm_api_key_fingerprint = _secret_fingerprint(cfg.llm_api_key)
    state._last_openai_api_key_fingerprint = _secret_fingerprint(cfg.openai_api_key)
    state._last_llm_temperature = cfg.llm_temperature
    state._last_llm_timeout = cfg.llm_timeout
    state._last_llm_max_retries = cfg.llm_max_retries
    state._last_llm_formality = cfg.llm_formality
    state._last_llm_style = cfg.llm_style
    state._last_llm_extra_body_json = cfg.llm_extra_body_json
    state._last_dashscope_api_key_fingerprint = _secret_fingerprint(cfg.dashscope_api_key)
    state._last_use_international_endpoint = cfg.use_international_endpoint
    state._last_parallel_fastest_mode = cfg.llm_parallel_fastest_mode
    _close_translation_apis(*old_apis)


def update_secondary_translator(state, cfg: TranslationConfig) -> None:
    """Check and update the secondary translator if the config changed."""
    new_secondary = _normalize_optional_language_code(cfg.secondary_target_language)
    current_secondary = getattr(state, "secondary_target_language", None)
    if new_secondary == current_secondary:
        state._translation_config = cfg
        return

    clear_translation_contexts(state, ("secondary_translator",))
    secondary_api = secondary = None

    if new_secondary:
        api_class = _get_api_class(cfg.translation_api_type)
        secondary_api, secondary = _build_context_translator(
            api_class, new_secondary, cfg,
            get_terminology_manager() if cfg.translation_api_type == "local_llm" else None,
            shared_api=_shared_local_api(state),
        )

    _replace_secondary_translator(state, secondary_api, secondary, new_secondary)
    state._translation_config = cfg
    logger.info("Secondary translator updated: %s -> %s", current_secondary, new_secondary)


# ── Translation execution ─────────────────────────────────────────────

def translate_with_backend(
    translator_instance: ContextAwareTranslator,
    text: str,
    target_language: str,
    previous_translation: Optional[str] = None,
    previous_source_text: Optional[str] = None,
    detected_source_language: Optional[str] = None,
    source_language: str = "auto",
    context_prefix: str = "",
    record_history: bool = True,
    include_history: bool = True,
    exclude_utterance_id: Optional[str] = None,
) -> str:
    """Translate *text* with *translator_instance*."""
    translate_kwargs = {
        "source_language": source_language,
        "target_language": target_language,
        "context_prefix": context_prefix,
        "is_partial": False,
        "record_history": record_history,
        "include_history": include_history,
    }
    if previous_translation is not None:
        translate_kwargs["previous_translation"] = previous_translation
    if exclude_utterance_id is not None:
        translate_kwargs["exclude_utterance_id"] = exclude_utterance_id
    if previous_source_text is not None:
        translate_kwargs["previous_source_text"] = previous_source_text
    if detected_source_language is not None:
        translate_kwargs["detected_source_language"] = detected_source_language

    t0 = time.perf_counter()
    result = translator_instance.translate(text, **translate_kwargs)
    api_ms = int((time.perf_counter() - t0) * 1000)
    backend = type(getattr(translator_instance, "api", translator_instance)).__name__
    print(f'[耗时] 翻译API {backend} {api_ms}ms 目标={target_language} 字数={len(text or "")}')
    return result


def reverse_translation(
    backwards_translator: ContextAwareTranslator,
    translated_text: str,
    source_language: str,
    target_language: str,
    *,
    record_history: bool = True,
) -> Optional[str]:
    """Reverse-translate the result (e.g. for verification display)."""
    try:
        options = {} if record_history else {"record_history": False}
        result = backwards_translator.translate(
            translated_text,
            source_language=source_language,
            target_language=target_language,
            **options,
        )
        return result
    except Exception as e:
        logger.warning("Reverse translation failed: %s", e)
        return None
