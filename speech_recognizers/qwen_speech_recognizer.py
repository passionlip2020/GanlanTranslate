from __future__ import annotations

import base64
from contextlib import suppress
import threading
import time
from typing import Any, Dict, Optional, Set

from proxy_detector import refresh_system_proxy_env

from dashscope.audio.qwen_omni import (
    MultiModality,
    OmniRealtimeCallback,
    OmniRealtimeConversation,
)

try:
    from dashscope.audio.qwen_omni.omni_realtime import TranscriptionParams
except ImportError:  # pragma: no cover
    class TranscriptionParams:  # type: ignore[override]
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

from .base_speech_recognizer import (
    RecognitionEvent,
    SpeechRecognitionCallback,
    SpeechRecognizer,
)
from vrcx_context_bridge import build_asr_context_text

__all__ = ["QwenSpeechRecognizer"]

_SESSION_FINISH_TIMEOUT = 5
_MAX_CLOSING_CONVERSATIONS = 4


class _QwenOmniCallbackAdapter(OmniRealtimeCallback):
    """Bridge Qwen realtime callbacks to the generic recognizer callback."""

    def __init__(
        self,
        recognizer: "QwenSpeechRecognizer",
        user_callback: SpeechRecognitionCallback,
    ) -> None:
        self._recognizer = recognizer
        self._user_callback = user_callback
        self._conversation: Optional[OmniRealtimeConversation] = None
        self._items: Dict[str, Dict[str, str]] = {}

    def attach_conversation(self, conversation: OmniRealtimeConversation) -> None:
        self._conversation = conversation

    def detach(self) -> None:
        self._conversation = None
        self._items.clear()

    # ------------------------------------------------------------------
    # OmniRealtimeCallback interface
    # ------------------------------------------------------------------
    def on_open(self) -> None:  # type: ignore[override]
        if self._conversation is not None:
            self._user_callback.on_session_started()

    def on_close(self, code, msg) -> None:  # type: ignore[override]
        print(f"[WebSocket] Connection closed: code={code}, msg={msg}")
        if self._recognizer._notify_closed(self):
            self._user_callback.on_session_stopped()

    def on_event(self, message: Dict[str, Any]) -> None:  # type: ignore[override]
        if self._conversation is None or not isinstance(message, dict):
            return
        event_type = message.get("type")
        if event_type not in ("conversation.item.input_audio_transcription.completed", "session.finished"):
            with self._recognizer._lock:
                if self._recognizer._adapter is not self:
                    return
        if event_type == "session.created":
            self._handle_session_created(message)
        elif event_type == "session.updated":
            self._handle_session_updated(message)
        elif event_type == "input_audio_buffer.speech_started":
            self._handle_speech_started(message)
        elif event_type == "input_audio_buffer.speech_stopped":
            self._handle_speech_stopped(message)
        elif event_type == "input_audio_buffer.committed":
            self._handle_audio_committed(message)
        elif event_type == "conversation.item.input_audio_transcription.text":
            self._handle_transcription_text(message)
        elif event_type == "conversation.item.input_audio_transcription.completed":
            self._handle_transcription_completed(message)
        elif event_type == "conversation.item.input_audio_transcription.failed":
            self._handle_transcription_failed(message)
        elif event_type == "session.finished":
            self._recognizer._handle_session_finished(self)
        elif event_type == "response.done":
            self._recognizer._update_metrics(self._conversation)
        elif event_type == "error":
            self._handle_error(message)

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------
    def _handle_session_created(self, message: Dict[str, Any]) -> None:
        session = message.get("session") or {}
        session_id = session.get("id")
        if session_id:
            self._recognizer._update_session_id(str(session_id))

    def _handle_session_updated(self, message: Dict[str, Any]) -> None:
        session = message.get("session") or {}
        session_id = session.get("id")
        if session_id:
            self._recognizer._update_session_id(str(session_id))
        if ready := getattr(self._user_callback, "on_session_ready", None):
            ready()

    def _handle_speech_started(self, message: Dict[str, Any]) -> None:
        self._recognizer._mark_input_speech_started(message.get("item_id"))

    def _handle_speech_stopped(self, message: Dict[str, Any]) -> None:
        self._recognizer._mark_input_speech_stopped(message.get("item_id"))

    def _handle_audio_committed(self, message: Dict[str, Any]) -> None:
        self._recognizer._track_transcription_item(message.get("item_id"))

    def _handle_transcription_text(self, message: Dict[str, Any]) -> None:
        item_id = message.get("item_id")
        if not item_id:
            return
        self._recognizer._track_transcription_item(item_id)
        fixed = message.get("text") or ""
        stash = message.get("stash") or ""
        combined = f"{fixed}{stash}"
        # print(f"Intermediate recognized text: {combined}")
        self._items[item_id] = {"fixed": fixed, "stash": stash}
        if not combined:
            return
        
        if combined.startswith("<asr_text>"):
            result = combined[len("<asr_text>") :]
        else:
            result = combined

        self._recognizer._record_partial_result(result)

        event = RecognitionEvent(text=result, is_final=False, raw=message)
        self._user_callback.on_result(event)

    def _handle_transcription_completed(self, message: Dict[str, Any]) -> None:
        item_id = message.get("item_id")
        transcript = message.get("transcript") or ""
        if not transcript and item_id and item_id in self._items:
            cache = self._items[item_id]
            transcript = f"{cache.get('fixed', '')}{cache.get('stash', '')}"
        if transcript:
            if transcript.startswith("<asr_text>"):
                result = transcript[len("<asr_text>") :]
            else:
                result = transcript

            if self._recognizer._should_emit_server_final_result(self):
                event = RecognitionEvent(text=result, is_final=True, raw=message)
                self._user_callback.on_result(event)
        if item_id:
            self._items.pop(item_id, None)
            self._recognizer._mark_transcription_item_done(item_id, self)

    def _handle_transcription_failed(self, message: Dict[str, Any]) -> None:
        item_id = message.get("item_id")
        if item_id:
            self._items.pop(item_id, None)
            self._recognizer._mark_transcription_item_done(item_id)
        error = message.get("error") or {}
        detail = error.get("message") or "Recognition failed"
        code = error.get("code")
        if code:
            detail = f"{detail} (code={code})"
        self._user_callback.on_error(RuntimeError(detail))

    def _handle_error(self, message: Dict[str, Any]) -> None:
        error = message.get("error") or {}
        detail = error.get("message") or "Unknown error"
        code = error.get("code")
        if code:
            detail = f"{detail} (code={code})"
        event_id = error.get("event_id")
        if event_id:
            detail = f"{detail} [event_id={event_id}]"
        self._user_callback.on_error(RuntimeError(detail))


class QwenSpeechRecognizer(SpeechRecognizer):
    """Speech recognizer backed by the Qwen realtime ASR API."""

    def __init__(self, callback: SpeechRecognitionCallback, **recognition_kwargs: Any) -> None:
        self._lock = threading.Lock()
        self._conversation: Optional[OmniRealtimeConversation] = None
        self._adapter: Optional[_QwenOmniCallbackAdapter] = None
        self._callback: Optional[SpeechRecognitionCallback] = None
        self._session_id: Optional[str] = None
        self._last_response_id: Optional[str] = None
        self._last_first_text_delay: Optional[int] = None
        self._last_first_audio_delay: Optional[int] = None
        self._paused: bool = False
        self._last_partial_text: str = ""
        self._pause_started_at: Optional[float] = None
        self._pause_finalize_timer: Optional[threading.Timer] = None
        self._pause_sequence: int = 0
        self._suppressed_server_final_sequence: Optional[int] = None
        self._closing_conversations: Dict[
            _QwenOmniCallbackAdapter,
            tuple[OmniRealtimeConversation, threading.Timer, threading.Event],
        ] = {}
        self._keepalive_thread: Optional[threading.Thread] = None
        self._keepalive_stop_event: Optional[threading.Event] = None
        self._keepalive_conversation = None
        self._connection_closed: bool = False  # 标记连接是否已关闭
        self._should_run: bool = False  # 标记服务是否应该运行（用于自动重连）

        options = dict(recognition_kwargs)
        self._model = options.pop("model", "qwen3-asr-flash-realtime")
        self._url = options.pop("url", "wss://dashscope.aliyuncs.com/api-ws/v1/realtime")
        self._enable_turn_detection: Optional[bool] = options.pop("enable_turn_detection", True)
        self._turn_detection_threshold: Optional[float] = options.pop("turn_detection_threshold", 0.2)
        self._turn_detection_silence_duration_ms: Optional[int] = options.pop(
            "turn_detection_silence_duration_ms",
            800,
        )
        self._input_audio_format = options.pop("input_audio_format", "pcm")
        self._sample_rate = options.pop("sample_rate", 16000)
        self._pause_finalize_timeout_ms = max(0, int(options.pop("pause_finalize_timeout_ms", 500)))
        self._language = options.pop("language", None)
        self._corpus_text = options.pop("corpus_text", None)
        self._applied_transcription_corpus_text: Optional[str] = None
        self._input_speech_active: bool = False
        self._active_transcription_item_ids: Set[str] = set()
        self._pending_transcription_corpus_text: Optional[str] = None
        self._enable_input_audio_transcription = options.pop("enable_input_audio_transcription", True)
        self._transcription_params: Optional[TranscriptionParams] = options.pop("transcription_params", None)
        self._keepalive_interval = options.pop("keepalive_interval", 30)  # 心跳间隔（秒）
        self._conversation_kwargs = dict(options.pop("conversation_kwargs", {}))
        self._update_session_overrides = dict(options.pop("update_session_kwargs", {}))
        if options:
            self._update_session_overrides.update(options)
        if "model" not in self._conversation_kwargs:
            self._conversation_kwargs["model"] = self._model
        if "url" not in self._conversation_kwargs:
            self._conversation_kwargs["url"] = self._url

        self.set_callback(callback)

    # ------------------------------------------------------------------
    # SpeechRecognizer interface
    # ------------------------------------------------------------------
    def set_callback(self, callback: SpeechRecognitionCallback) -> None:
        if callback is None:
            raise ValueError("callback must not be None")
        with self._lock:
            if self._conversation is not None:
                raise RuntimeError("Callback already configured; create a new recognizer instance instead.")
            self._callback = callback

    def start(self) -> None:
        with self._lock:
            if self._conversation is not None:
                return
            self._should_run = True  # 标记服务应该运行
            self._connection_closed = False
            adapter = self._create_adapter()
            conversation = OmniRealtimeConversation(callback=adapter, **self._conversation_kwargs)
            adapter.attach_conversation(conversation)
            self._conversation = conversation
            self._adapter = adapter
            self._session_id = None
            self._last_response_id = None
            self._last_first_text_delay = None
            self._last_first_audio_delay = None
            self._paused = False
            self._last_partial_text = ""
            self._pause_started_at = None
            self._pause_sequence = 0
            self._suppressed_server_final_sequence = None
            self._applied_transcription_corpus_text = None
            self._input_speech_active = False
            self._active_transcription_item_ids.clear()
            self._pending_transcription_corpus_text = None

        try:
            refresh_system_proxy_env()
            conversation.connect()
            corpus_text = self._resolve_corpus_text()
            update_kwargs = self._build_update_session_kwargs(corpus_text)
            conversation.update_session(**update_kwargs)
            with self._lock:
                if self._conversation is not conversation:
                    raise RuntimeError("Qwen session closed during connection setup")
                self._applied_transcription_corpus_text = corpus_text
            
            # 启动心跳线程
            self._start_keepalive(conversation)
            print("[WebSocket] Connection established successfully.")
        except Exception:
            self._teardown_conversation(expected=conversation)
            raise

    def stop(self) -> None:
        self._stop(commit=True)

    def pause_for_standby(self) -> None:
        self._stop(commit=False)

    def _stop(self, *, commit: bool) -> None:
        # 标记服务不应该运行（禁用自动重连）
        with self._lock:
            self._should_run = False

        self._cancel_pause_finalize_timer()
        
        with self._lock:
            closing = [self._pop_closing_locked(adapter) for adapter in list(self._closing_conversations)]

        self._teardown_conversation(commit=commit and not self._enable_turn_detection)
        for conversation in closing:
            self._close_conversation(conversation)
        self._stop_keepalive()
        with self._lock:
            self._paused = False
            self._last_partial_text = ""
            self._pause_started_at = None
            self._pause_sequence = 0
            self._suppressed_server_final_sequence = None
            self._input_speech_active = False
            self._active_transcription_item_ids.clear()
            self._pending_transcription_corpus_text = None

    def send_audio_frame(self, data: bytes) -> None:
        if not data:
            return
        
        # 检查是否需要重连
        should_reconnect = False
        with self._lock:
            if self._paused:
                return
            # 检查连接是否已关闭且应该运行
            if self._connection_closed and self._should_run:
                should_reconnect = True
                self._connection_closed = False  # 重置标志，准备重连
        
        # 如果需要重连，在锁外执行重连
        if should_reconnect:
            try:
                self._reconnect()
            except Exception as e:
                print(f"[WebSocket] Reconnection failed: {e}")
                with self._lock:
                    self._connection_closed = True  # 重连失败，重新标记
                return
        
        self._refresh_dynamic_transcription_context()
        conversation = self._require_conversation()
        self._start_keepalive(conversation)
        audio_b64 = base64.b64encode(data).decode("ascii")
        try:
            conversation.append_audio(audio_b64)
        except Exception as e:
            print(f"[WebSocket] Error sending audio: {e}")
            # 标记连接已关闭，下次发送时会尝试重连
            with self._lock:
                if self._conversation is conversation:
                    self._connection_closed = True
            raise

    def pause(self) -> None:
        conversation: Optional[OmniRealtimeConversation] = None
        adapter: Optional[_QwenOmniCallbackAdapter] = None
        expired = None
        finished = None
        with self._lock:
            if self._paused:
                return
            self._paused = True
            self._pause_started_at = time.monotonic()
            self._pause_sequence += 1
            self._suppressed_server_final_sequence = None
            conversation = self._conversation
            adapter = self._adapter
            if conversation is not None and adapter is not None:
                if len(self._closing_conversations) >= _MAX_CLOSING_CONVERSATIONS:
                    expired = self._pop_closing_locked(next(iter(self._closing_conversations)))
                timer = threading.Timer(_SESSION_FINISH_TIMEOUT, self._expire_conversation, args=(adapter,))
                timer.daemon = True
                finished = threading.Event()
                self._closing_conversations[adapter] = conversation, timer, finished
                timer.start()
                self._signal_keepalive_locked()
                self._conversation = None
                self._adapter = None
                self._connection_closed = True

        self._cancel_pause_finalize_timer()

        if expired is not None:
            self._close_conversation(expired)
        if conversation is not None and finished is not None:
            try:
                # Own the deadline and close once, even when the SDK never receives a reply.
                conversation.end_session_async()
                if not finished.wait(_SESSION_FINISH_TIMEOUT):
                    self._expire_conversation(adapter)
            except Exception as e:
                print(f"[WebSocket] Error finishing session on pause: {e}")
                self._expire_conversation(adapter)
            finally:
                self._stop_keepalive(conversation)

    def resume(self) -> None:
        should_reconnect = False
        self._cancel_pause_finalize_timer()
        with self._lock:
            if not self._paused:
                return  # 已经在运行
            self._paused = False
            self._pause_started_at = None
            # 检查连接是否已关闭
            if self._connection_closed and self._should_run:
                should_reconnect = True
                self._connection_closed = False
        
        # 如果连接已关闭，尝试重连
        if should_reconnect:
            try:
                print("[WebSocket] Connection was closed during pause, reconnecting...")
                self._reconnect()
            except Exception as e:
                print(f"[WebSocket] Reconnection on resume failed: {e}")
                with self._lock:
                    self._connection_closed = True

    def get_last_request_id(self) -> Optional[str]:
        with self._lock:
            return self._last_response_id or self._session_id

    def get_first_package_delay(self) -> Optional[int]:
        with self._lock:
            return self._last_first_text_delay

    def get_last_package_delay(self) -> Optional[int]:
        with self._lock:
            return self._last_first_audio_delay

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _record_partial_result(self, text: str) -> None:
        if not text:
            return
        with self._lock:
            if self._paused and self._suppressed_server_final_sequence == self._pause_sequence:
                return
            self._last_partial_text = text

    def _should_emit_server_final_result(self, adapter) -> bool:
        pause_elapsed_ms: Optional[int] = None
        with self._lock:
            if self._adapter is not adapter:
                if adapter not in self._closing_conversations:
                    return False
                if self._adapter is not None or not self._paused:
                    return True  # A delayed final from the preceding session.
            timer, self._pause_finalize_timer = self._pause_finalize_timer, None
            if timer is not None:
                timer.cancel()
            pause_started_at = self._pause_started_at
            self._pause_started_at = None
            self._last_partial_text = ""
            if self._suppressed_server_final_sequence == self._pause_sequence:
                self._suppressed_server_final_sequence = None
                return False
        if pause_started_at is not None:
            pause_elapsed_ms = int(round((time.monotonic() - pause_started_at) * 1000))
            print(f"[Qwen] pause 到最终结果耗时: {pause_elapsed_ms}ms")
        return True

    def _cancel_pause_finalize_timer(self) -> None:
        with self._lock:
            timer = self._pause_finalize_timer
            self._pause_finalize_timer = None
        if timer is not None:
            timer.cancel()

    def _create_adapter(self) -> _QwenOmniCallbackAdapter:
        if self._callback is None:
            raise RuntimeError("Callback not configured; call set_callback first.")
        return _QwenOmniCallbackAdapter(self, self._callback)

    def _require_conversation(self) -> OmniRealtimeConversation:
        with self._lock:
            conversation = self._conversation
        if conversation is None:
            raise RuntimeError("Speech recognizer not started; call start() first.")
        return conversation

    def _resolve_transcription_params(self) -> TranscriptionParams:
        if self._transcription_params is not None:
            return self._transcription_params
        corpus_text = self._resolve_corpus_text()
        return self._build_transcription_params(corpus_text)

    def _resolve_corpus_text(self) -> str:
        return build_asr_context_text(self._corpus_text or "")

    def _build_transcription_params(self, corpus_text: Optional[str] = None) -> TranscriptionParams:
        params: Dict[str, Any] = {
            "sample_rate": self._sample_rate,
            "input_audio_format": self._input_audio_format,
        }
        if self._language:
            params["language"] = self._language
        if corpus_text:
            params["corpus_text"] = corpus_text
        return TranscriptionParams(**params)

    def _build_update_session_kwargs(self, corpus_text: Optional[str] = None) -> Dict[str, Any]:
        transcription_params = (
            self._transcription_params
            if self._transcription_params is not None
            else self._build_transcription_params(corpus_text)
        )
        update_kwargs: Dict[str, Any] = {
            "output_modalities": [MultiModality.TEXT],
            "enable_input_audio_transcription": self._enable_input_audio_transcription,
            "transcription_params": transcription_params,
        }
        if self._enable_turn_detection is not None:
            update_kwargs["enable_turn_detection"] = self._enable_turn_detection
        if self._enable_turn_detection:
            update_kwargs.setdefault("turn_detection_type", "server_vad")
            if self._turn_detection_threshold is not None:
                update_kwargs.setdefault("turn_detection_threshold", self._turn_detection_threshold)
            if self._turn_detection_silence_duration_ms is not None:
                update_kwargs.setdefault(
                    "turn_detection_silence_duration_ms",
                    self._turn_detection_silence_duration_ms,
                )
        else:
            update_kwargs.setdefault("turn_detection_type", None)
        update_kwargs.update(self._update_session_overrides)
        return update_kwargs

    def _is_transcription_context_idle_locked(self) -> bool:
        return not self._input_speech_active and not self._active_transcription_item_ids

    def _mark_input_speech_started(self, item_id: Optional[Any]) -> None:
        with self._lock:
            self._input_speech_active = True
            if item_id:
                self._active_transcription_item_ids.add(str(item_id))

    def _mark_input_speech_stopped(self, item_id: Optional[Any]) -> None:
        with self._lock:
            self._input_speech_active = False
            if item_id:
                self._active_transcription_item_ids.add(str(item_id))

    def _track_transcription_item(self, item_id: Optional[Any]) -> None:
        if not item_id:
            return
        with self._lock:
            self._active_transcription_item_ids.add(str(item_id))

    def _mark_transcription_item_done(self, item_id: Optional[Any], adapter=None) -> None:
        if item_id:
            with self._lock:
                if adapter is None or self._adapter is adapter:
                    self._active_transcription_item_ids.discard(str(item_id))

    def _apply_transcription_context_update(
        self,
        conversation: OmniRealtimeConversation,
        corpus_text: str,
    ) -> None:
        try:
            conversation.update_session(**self._build_update_session_kwargs(corpus_text))
        except Exception as e:
            print(f"[Qwen] Failed to refresh ASR context: {e}")
            return

        with self._lock:
            if self._conversation is conversation:
                self._applied_transcription_corpus_text = corpus_text
                self._pending_transcription_corpus_text = None

    def _refresh_dynamic_transcription_context(self) -> None:
        if self._transcription_params is not None:
            return

        corpus_text = self._resolve_corpus_text()
        with self._lock:
            conversation = self._conversation
            applied_corpus_text = self._applied_transcription_corpus_text
            if conversation is not None and corpus_text != applied_corpus_text:
                # Freeze the ASR context for the utterance currently being decoded.
                # Any changes are picked up before the next cloud recognition segment.
                if not self._is_transcription_context_idle_locked():
                    self._pending_transcription_corpus_text = corpus_text
                    return
        if conversation is None or corpus_text == applied_corpus_text:
            return

        self._apply_transcription_context_update(conversation, corpus_text)

    @staticmethod
    def _close_conversation(conversation: OmniRealtimeConversation) -> None:
        with suppress(Exception):
            conversation.close()
        thread = getattr(conversation, "thread", None)
        if isinstance(thread, threading.Thread) and thread is not threading.current_thread() and thread.is_alive():
            thread.join(timeout=2.0)

    def _pop_closing_locked(self, adapter):
        closing = self._closing_conversations.pop(adapter, None)
        if closing is None:
            return None
        conversation, timer, finished = closing
        timer.cancel()
        adapter.detach()
        finished.set()
        return conversation

    def _expire_conversation(self, adapter):
        with self._lock:
            conversation = self._pop_closing_locked(adapter)
        if conversation is not None:
            self._close_conversation(conversation)

    def _teardown_conversation(self, *, commit=False, expected=None) -> None:
        with self._lock:
            conversation = self._conversation
            if conversation is None or (expected is not None and conversation is not expected):
                return
            self._signal_keepalive_locked()
            if self._adapter is not None:
                self._adapter.detach()
            self._conversation = None
            self._adapter = None
            self._paused = False
            self._input_speech_active = False
            self._active_transcription_item_ids.clear()
            self._pending_transcription_corpus_text = None
        if commit:
            with suppress(Exception):
                conversation.commit()
        self._close_conversation(conversation)
        self._stop_keepalive(conversation)

    def _update_metrics(self, conversation: Optional[OmniRealtimeConversation]) -> None:
        conv = conversation or self._conversation
        if conv is None:
            return
        response_id: Optional[str] = None
        first_text_delay: Optional[int] = None
        first_audio_delay: Optional[int] = None
        with suppress(Exception):
            response_id = conv.get_last_response_id()
        with suppress(Exception):
            first_text_delay = conv.get_last_first_text_delay()
        with suppress(Exception):
            first_audio_delay = conv.get_last_first_audio_delay()
        with self._lock:
            if response_id is not None:
                self._last_response_id = response_id
            if first_text_delay is not None:
                self._last_first_text_delay = first_text_delay
            if first_audio_delay is not None:
                self._last_first_audio_delay = first_audio_delay

    def _update_session_id(self, session_id: str) -> None:
        with self._lock:
            self._session_id = session_id

    def _handle_session_finished(self, adapter: _QwenOmniCallbackAdapter) -> None:
        conversation: Optional[OmniRealtimeConversation] = None
        with self._lock:
            conversation = self._pop_closing_locked(adapter)
            if conversation is None and self._adapter is adapter:
                conversation = self._conversation
        if conversation is not None:
            self._close_conversation(conversation)

    def _notify_closed(self, adapter: Optional[_QwenOmniCallbackAdapter] = None) -> bool:
        with self._lock:
            if adapter is not None and adapter in self._closing_conversations:
                self._pop_closing_locked(adapter)
                return False
            if adapter is not None and self._adapter is not adapter:
                return False
            self._connection_closed = True  # 标记连接已关闭
            # SDK callbacks run on the WebSocket thread. Signal only.
            self._signal_keepalive_locked()
            if self._adapter is not None:
                self._adapter.detach()
            self._conversation = None
            self._adapter = None
            # 注意：不要重置 _paused，因为可能需要保持暂停状态
            # 也不要重置 _should_run，因为可能需要自动重连
            self._input_speech_active = False
            self._active_transcription_item_ids.clear()
            self._pending_transcription_corpus_text = None
        return True

    def _reconnect(self) -> None:
        """重新建立WebSocket连接"""
        print("[WebSocket] Starting reconnection...")
        
        # 清理旧连接
        self._teardown_conversation()
        
        with self._lock:
            if not self._should_run:
                print("[WebSocket] Service is stopped, cancelling reconnection.")
                return
            
            self._connection_closed = False
            adapter = self._create_adapter()
            conversation = OmniRealtimeConversation(callback=adapter, **self._conversation_kwargs)
            adapter.attach_conversation(conversation)
            self._conversation = conversation
            self._adapter = adapter
            self._input_speech_active = False
            self._active_transcription_item_ids.clear()
            self._pending_transcription_corpus_text = None

        try:
            refresh_system_proxy_env()
            conversation.connect()
            corpus_text = self._resolve_corpus_text()
            update_kwargs = self._build_update_session_kwargs(corpus_text)
            conversation.update_session(**update_kwargs)
            with self._lock:
                if self._conversation is not conversation:
                    raise RuntimeError("Qwen session closed during connection setup")
                self._applied_transcription_corpus_text = corpus_text
            
            # 重新启动心跳线程
            self._start_keepalive(conversation)
            print("[WebSocket] Reconnection successful!")
        except Exception as e:
            print(f"[WebSocket] Reconnection failed: {e}")
            self._teardown_conversation(expected=conversation)
            raise

    def _start_keepalive(self, conversation) -> None:
        with self._lock:
            if self._conversation is not conversation or not self._should_run:
                return
            if self._keepalive_thread is not None and self._keepalive_thread.is_alive():
                return
            stop = threading.Event()
            thread = threading.Thread(
                target=self._keepalive_worker, args=(conversation, stop),
                daemon=True, name="QwenKeepalive",
            )
            self._keepalive_stop_event = stop
            self._keepalive_conversation = conversation
            self._keepalive_thread = thread
            thread.start()

    def _signal_keepalive_locked(self) -> None:
        if self._keepalive_stop_event is not None:
            self._keepalive_stop_event.set()

    def _stop_keepalive(self, conversation=None) -> None:
        with self._lock:
            thread = self._keepalive_thread
            if thread is None or (conversation is not None and self._keepalive_conversation is not conversation):
                return
            self._signal_keepalive_locked()
            if thread is threading.current_thread():
                return
        if thread.is_alive():
            thread.join(timeout=2.0)
        with self._lock:
            if self._keepalive_thread is thread and not thread.is_alive():
                self._keepalive_thread = None
                self._keepalive_stop_event = None
                self._keepalive_conversation = None

    def _keepalive_worker(self, conversation, stop: threading.Event) -> None:
        frames = int((self._sample_rate or 16000) * 0.1)
        silence = base64.b64encode(b'\x00' * (frames * 2)).decode("ascii")
        while not stop.wait(self._keepalive_interval):
            with self._lock:
                if self._conversation is not conversation or stop.is_set():
                    return
                paused = self._paused
            if paused:
                with suppress(Exception):
                    conversation.append_audio(silence)
