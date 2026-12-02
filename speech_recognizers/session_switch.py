"""Start replacement ASR sessions before connecting them to live audio and outputs."""

import asyncio
from threading import Event, RLock

from .base_speech_recognizer import SpeechRecognitionCallback


class SessionCallback(SpeechRecognitionCallback):
    def __init__(self, downstream, backend, *, active=False):
        self._downstream = downstream
        self._wait_for_server = backend in {'qwen', 'qwen_audio3', 'dashscope'}
        self._lock = RLock()
        self._ready = Event()
        self._active = active
        self._started = False
        self._error = None

    def on_session_started(self):
        with self._lock:
            self._started = True
            if self._active:
                self._downstream.on_session_started()
            elif not self._wait_for_server:
                self._ready.set()

    def on_session_ready(self):
        self._ready.set()

    def on_session_stopped(self):
        with self._lock:
            self._started = False
            if self._active:
                self._downstream.on_session_stopped()
            else:
                self._ready.set()

    def on_error(self, error):
        with self._lock:
            if self._active:
                self._downstream.on_error(error)
            else:
                self._error = error
                self._ready.set()

    def on_result(self, event):
        with self._lock:
            if self._active:
                self._downstream.on_result(event)

    def check_ready(self):
        with self._lock:
            if self._error is not None:
                raise RuntimeError(str(self._error))
            if not self._started or not self._ready.is_set():
                raise RuntimeError('The ASR service did not confirm session startup')

    def start_and_wait(self, recognizer):
        recognizer.start()
        self._ready.wait(timeout=12)
        self.check_ready()

    def activate(self):
        with self._lock:
            self._active = True
            if self._started:
                self._downstream.on_session_started()

    def deactivate(self):
        with self._lock:
            self._active = False


def suspend_recognizer_for_standby(recognizer, backend):
    discard = getattr(recognizer, 'discard_pending_audio', None)
    if discard is not None:
        discard()
    if backend == 'local':
        recognizer.pause()
    elif backend == 'qwen' and hasattr(type(recognizer), 'pause_for_standby'):
        recognizer.pause_for_standby()
    else:
        recognizer.stop()


async def retire_recognizer(state, recognizer, *, executor=None):
    if recognizer is None:
        return
    try:
        await asyncio.get_running_loop().run_in_executor(executor or state.asr_send_executor, recognizer.stop)
    except Exception:
        # A failed/closed startup can leave no live session to stop.
        pass
