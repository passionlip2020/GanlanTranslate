import asyncio
import inspect
import threading
from typing import Optional

from .base import BaseTranslationAPI
from .._proxy import refresh_system_proxy

try:
    from googletrans import Translator as GoogleWebTranslatorAPI
except ImportError:
    raise ImportError(
        "googletrans not installed. Run: pip install streaming-translation[google]"
    )


class GoogleWebAPI(BaseTranslationAPI):
    """Google Web Translator API wrapper (via googletrans)."""

    SUPPORTS_CONTEXT = False

    def __init__(self, proxy_url: Optional[str] = None):
        self._lock = threading.Lock()
        self._loop = None
        self._explicit_proxy_url = proxy_url
        self.proxy_url = proxy_url if proxy_url is not None else refresh_system_proxy()
        self.google_translator = self._build_translator()

    def _build_translator(self):
        if self.proxy_url:
            return GoogleWebTranslatorAPI(proxy=self.proxy_url)
        return GoogleWebTranslatorAPI()

    def _refresh_proxy(self) -> None:
        if self._explicit_proxy_url is not None:
            return
        current_proxy = refresh_system_proxy()
        if current_proxy != self.proxy_url:
            self.proxy_url = current_proxy
            self._close_translator()
            self.google_translator = self._build_translator()

    def _close_translator(self):
        client = getattr(self.google_translator, "client", None)
        close = getattr(client, "aclose", None) or getattr(self.google_translator, "close", None)
        if callable(close):
            result = close()
            if inspect.isawaitable(result):
                if self._loop is None:
                    self._loop = asyncio.new_event_loop()
                self._loop.run_until_complete(result)

    def close(self):
        with self._lock:
            try:
                self._close_translator()
            finally:
                if self._loop is not None:
                    self._loop.close()
                    self._loop = None

    async def _translate_async(
        self, text: str, source_language: str, target_language: str
    ) -> str:
        result = await self.google_translator.translate(
            text, src=source_language, dest=target_language
        )
        return result.text

    def translate(
        self,
        text: str,
        source_language: str = "auto",
        target_language: str = "zh-CN",
        context: Optional[str] = None,
        **kwargs,
    ) -> str:
        if context is not None:
            raise NotImplementedError(
                "Google Web Translator does not support native context. "
                "Use ContextAwareTranslator wrapper instead."
            )
        with self._lock:
            self._refresh_proxy()
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
            return self._loop.run_until_complete(
                self._translate_async(text, source_language, target_language)
            )
