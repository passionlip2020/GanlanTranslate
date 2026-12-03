from __future__ import annotations

import logging
import threading
import time
from typing import Any, Optional

from dashscope.audio.asr import Recognition, RecognitionCallback, RecognitionResult
from proxy_detector import refresh_system_proxy_env

from .base_speech_recognizer import (
    RecognitionEvent,
    SpeechRecognitionCallback,
    SpeechRecognizer,
)

logger = logging.getLogger(__name__)
_empty_session_logger = logger.getChild("empty_session")
# The application defaults to ERROR, but these rate-limited diagnostics are
# useful even when general warning logs are disabled.
_empty_session_logger.setLevel(logging.WARNING)
_EMPTY_SESSION_LOG_INTERVAL = 60.0
_empty_session_log_lock = threading.Lock()
_last_empty_session_log = float("-inf")


def _log_empty_session(sent_frames, server_ready, empty, partial, final, reason):
    global _last_empty_session_log
    with _empty_session_log_lock:
        now = time.monotonic()
        if now - _last_empty_session_log < _EMPTY_SESSION_LOG_INTERVAL:
            return
        _last_empty_session_log = now
    _empty_session_logger.warning(
        "[DashScope] 空识别会话 sent_frames=%d server_ready=%s empty=%d partial=%d final=%d reason=%s",
        sent_frames, server_ready, empty, partial, final, reason,
    )


class _DashscopeCallbackAdapter(RecognitionCallback):
    """Adapter that normalizes DashScope events into generic recognition events."""

    def __init__(self, user_callback: SpeechRecognitionCallback) -> None:
        self._user_callback = user_callback
        self._stop_notify_lock = threading.Lock()
        self._stopped_notified = False
        self._session_active = False

    def begin_session(self) -> None:
        with self._stop_notify_lock:
            self._session_active = True
            self._end_reason = None
            self._sent_frames = 0
            self._server_ready = False
            self._empty = self._partial = self._final = 0
            self._has_text = False

    def mark_server_ready(self) -> None:
        with self._stop_notify_lock:
            if self._session_active:
                self._server_ready = True

    def count_sent_frame(self) -> None:
        with self._stop_notify_lock:
            if self._session_active:
                self._sent_frames += 1

    def request_end(self, reason: str) -> None:
        with self._stop_notify_lock:
            if self._session_active:
                self._end_reason = reason

    def finish_session(self, reason: str) -> None:
        with self._stop_notify_lock:
            if not self._session_active:
                return
            self._session_active = False
            if self._has_text:
                return
            summary = (
                self._sent_frames, self._server_ready, self._empty, self._partial,
                self._final, reason if reason.endswith("_failed") or reason == "error" else self._end_reason or reason,
            )
        _log_empty_session(*summary)

    def on_open(self) -> None:
        with self._stop_notify_lock:
            self._stopped_notified = False
        self._user_callback.on_session_started()

    def _notify_stopped_once(self) -> None:
        # DashScope normally invokes both on_complete and on_close for one stop.
        # The application lifecycle must observe that transition only once.
        with self._stop_notify_lock:
            if self._stopped_notified:
                duplicate = True
            else:
                duplicate = False
                self._stopped_notified = True
        if duplicate:
            return
        self._user_callback.on_session_stopped()

    def on_close(self) -> None:
        self.finish_session("close")
        self._notify_stopped_once()

    def on_complete(self) -> None:
        self.finish_session("complete")
        self._notify_stopped_once()

    def on_error(self, message) -> None:  # type: ignore[override]
        self.finish_session("error")
        # DashScope 1.25.24's RecognitionResult.__str__() may itself fail on
        # error responses because it expects a ``headers`` attribute. Never
        # stringify the SDK object as a fallback from this callback thread.
        def safe_attr(name: str):
            try:
                return getattr(message, name, None)
            except Exception:
                return None

        description = safe_attr("message") or safe_attr("error_message")
        code = safe_attr("code")
        request_id = safe_attr("request_id")
        if description is None:
            description = code or type(message).__name__
        error_message = str(description)
        if code is not None and str(code) not in error_message:
            error_message = f"{code}: {error_message}"
        if request_id is not None:
            error_message = f"{error_message} (request_id={request_id})"
        self._user_callback.on_error(RuntimeError(error_message))

    def on_event(self, result: RecognitionResult) -> None:
        sentence = result.get_sentence()
        text = sentence.get("text") if sentence else None
        is_final = bool(sentence) and RecognitionResult.is_sentence_end(sentence)
        with self._stop_notify_lock:
            if self._session_active:
                if sentence:
                    if is_final:
                        self._final += 1
                    else:
                        self._partial += 1
                if text and text.strip():
                    self._has_text = True
                else:
                    self._empty += 1
        if not text:
            return

        confidence = sentence.get("confidence")

        event = RecognitionEvent(
            text=text,
            is_final=is_final,
            confidence=confidence,
            raw=sentence,
        )
        self._user_callback.on_result(event)


class DashscopeSpeechRecognizer(SpeechRecognizer):
    """DashScope-backed implementation of the speech recognizer interface."""

    def __init__(self, callback: SpeechRecognitionCallback, **recognition_kwargs: Any) -> None:
        self._recognition_kwargs = recognition_kwargs
        self._recognition: Optional[Recognition] = None
        self._adapter: Optional[_DashscopeCallbackAdapter] = None
        self._callback: Optional[SpeechRecognitionCallback] = None
        # P2-15: mute（state.executor）、VAD 会话翻转（asr_send_executor）与
        # 音频发送可从不同线程并发进入本类；用可重入锁串行化生命周期关键段，
        # 避免无保护地并发操作 SDK 内部状态（pause 内部会嵌套调用 send/stop，
        # resume 会复用 start，因此用 RLock）。
        self._lifecycle_lock = threading.RLock()
        self.set_callback(callback)

    def set_callback(self, callback: SpeechRecognitionCallback) -> None:
        if callback is None:
            raise ValueError("callback must not be None")

        if self._recognition is not None:
            raise RuntimeError("Callback already configured; create a new recognizer instance instead.")

        self._callback = callback
        self._adapter = _DashscopeCallbackAdapter(callback)
        self._recognition = Recognition(callback=self._adapter, **self._recognition_kwargs)
        input_stream = getattr(self._recognition, "_input_stream_cycle", None)
        ready = getattr(callback, "on_session_ready", None)
        if input_stream is not None:
            adapter = self._adapter

            def acknowledged_input_stream():
                # DashScope only consumes this iterator after task-started.
                adapter.mark_server_ready()
                if ready is not None:
                    ready()
                for frame in input_stream():
                    adapter.count_sent_frame()
                    yield frame

            self._recognition._input_stream_cycle = acknowledged_input_stream

    def _require_recognition(self) -> Recognition:
        if self._recognition is None:
            raise RuntimeError("Speech recognizer not initialized; call set_callback first.")
        return self._recognition

    def start(self) -> None:
        refresh_system_proxy_env()
        self._start_recognition()

    def _start_recognition(self, **kwargs) -> None:
        with self._lifecycle_lock:
            recognition = self._require_recognition()
            if not getattr(recognition, "_running", False):
                self._adapter.begin_session()
            try:
                recognition.start(**kwargs)
            except Exception:
                if not getattr(recognition, "_running", False):
                    self._adapter.finish_session("start_failed")
                raise

    def _stop_recognition(self, reason: str) -> None:
        self._adapter.request_end(reason)
        try:
            self._require_recognition().stop()
        except Exception:
            self._adapter.finish_session("stop_failed")
            raise
        self._adapter.finish_session(reason)

    def stop(self) -> None:
        with self._lifecycle_lock:
            try:
                self._stop_recognition("stop")
            except Exception as e:
                # stop 失败意味着服务端 task 可能未结束（悬挂/继续计费），
                # 必须留下可观测的告警而不是静默吞掉；异常继续向上抛，
                # 由调用方决定后续处理。
                logger.warning(
                    '[Dashscope] 停止识别会话失败，服务端会话可能未正确结束: %s', e
                )
                raise

    def send_audio_frame(self, data: bytes) -> None:
        with self._lifecycle_lock:
            self._require_recognition().send_audio_frame(data)

    def pause(self) -> None:
        recognition = self._require_recognition()

        # 在暂停时主动发送少量静音帧，避免无音频直接 stop 触发后端报错。
        # 这部分原先在 main.py 中处理，现在下沉到具体后端实现。
        sample_rate = int(self._recognition_kwargs.get('sample_rate', 16000) or 16000)
        channels = int(self._recognition_kwargs.get('channels', 1) or 1)
        bytes_per_sample = 2  # int16
        silence_ms = 100
        silence_frames = max(1, int(sample_rate * silence_ms / 1000))
        silence_data = b'\x00' * (silence_frames * channels * bytes_per_sample)

        with self._lifecycle_lock:
            try:
                recognition.send_audio_frame(silence_data)
            except Exception as e:
                logger.warning('[Dashscope] 暂停前发送静音帧失败(忽略，继续停止会话): %s', e)
            try:
                self._stop_recognition("pause")
            except Exception as e:
                # 静音帧发送或 stop 失败都不阻断闭麦流程，但 stop 失败时
                # 服务端会话可能悬挂，必须告警留痕。
                logger.warning(
                    '[Dashscope] 暂停时停止会话失败，服务端会话可能未正确结束: %s', e
                )

    def resume(self) -> None:
        self.start()

    def get_last_request_id(self) -> Optional[str]:
        return self._require_recognition().get_last_request_id()

    def get_first_package_delay(self) -> Optional[int]:
        return self._require_recognition().get_first_package_delay()

    def get_last_package_delay(self) -> Optional[int]:
        return self._require_recognition().get_last_package_delay()
