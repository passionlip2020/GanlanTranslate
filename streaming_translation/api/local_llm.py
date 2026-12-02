from threading import Event

from local_translation.engine import LocalTranslationEngine
from local_translation.model_manager import DEFAULT_MODEL
from .base import BaseTranslationAPI
from .openrouter import OpenRouterAPI


class LocalLLMAPI(BaseTranslationAPI):
    SUPPORTS_CONTEXT = True
    needs_api_key = False

    def __init__(
        self, model=DEFAULT_MODEL, custom_path="", n_gpu_layers=-1, n_ctx=2048,
        formality="medium", style="standard", **kwargs,
    ):
        self.engine = LocalTranslationEngine(model, custom_path, n_gpu_layers, n_ctx)
        self.formality = formality
        self.style = style
        self._closed = Event()

    def translate(
        self, text, source_language="auto", target_language="zh-CN",
        context=None, context_pairs=None, **kwargs,
    ):
        if not text.strip() or self._closed.is_set():
            return ""
        source = kwargs.get("detected_source_language") or source_language
        try:
            return self.engine.translate(
                text,
                source_language=OpenRouterAPI._describe_language(source),
                target_language=OpenRouterAPI._describe_language(target_language),
                formality=OpenRouterAPI._get_formality_guide(target_language, self.formality),
                style=OpenRouterAPI._get_style_guide(target_language, self.style),
                context=context, context_pairs=context_pairs, cancelled=self._closed.is_set,
            )
        except (RuntimeError, OSError, ValueError, ImportError) as exc:
            return f"[ERROR] {exc}"

    def close(self):
        self._closed.set()
        self.engine.unload()
